#!/usr/bin/env python
"""Batch inference runner for CTransformer segmentation.

Drives 3_run_segmentation.py across multiple samples using a dataset manifest
and a YAML config template. Supports multi-GPU parallelism.

Usage examples:

    # Process all samples in a manifest using a template config
    python batch_run_segmentation.py \\
        --manifest my_dataset.json \\
        --template-cfg para_config/3_TUNETr_running_cross_species.yaml \\
        --gpu 0

    # Dry-run (print commands only)
    python batch_run_segmentation.py \\
        --manifest my_dataset.json \\
        --template-cfg para_config/3_TUNETr_running_cross_species.yaml \\
        --dry-run

    # Multi-GPU: assign samples round-robin
    python batch_run_segmentation.py \\
        --manifest my_dataset.json \\
        --template-cfg para_config/3_TUNETr_running_cross_species.yaml \\
        --gpu 0,1

    # Filter specific samples
    python batch_run_segmentation.py \\
        --manifest my_dataset.json \\
        --template-cfg para_config/3_TUNETr_running_cross_species.yaml \\
        --sample-ids ascidian_01,ascidian_02 \\
        --gpu 0
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

# Add repo root to path for imports (if running standalone)
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass
class RunResult:
    sample_id: str
    returncode: int
    runtime_seconds: float
    command: list[str]
    stdout: str = ""
    stderr: str = ""


@dataclass
class BatchResult:
    results: list[RunResult] = field(default_factory=list)
    total_runtime_seconds: float = 0.0

    @property
    def success_count(self) -> int:
        return sum(1 for r in self.results if r.returncode == 0)

    @property
    def failure_count(self) -> int:
        return sum(1 for r in self.results if r.returncode != 0)


def load_manifest(manifest_path: Path) -> dict:
    """Load a DatasetManifest JSON."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_template_config(template_path: Path) -> dict:
    """Load a YAML config template."""
    with open(template_path, "r") as f:
        return yaml.safe_load(f)


def generate_per_sample_config(
    template: dict,
    sample: dict,
    output_dir: Path,
    template_path: Optional[Path] = None,
) -> Path:
    """Generate a YAML config for a single sample.

    Parameters
    ----------
    template : dict
        Parsed template YAML.
    sample : dict
        A SampleRecord dict from the manifest.
    output_dir : Path
        Directory to write the generated YAML.
    template_path : Path, optional
        Original template path for reference.

    Returns
    -------
    Path
        Path to the generated YAML file.
    """
    cfg = dict(template)
    cfg["run_data_path"] = template.get("run_data_path", str(output_dir.parent))
    cfg["output_data_path"] = str(output_dir / "output")
    cfg["running_embryo_names"] = [sample["sample_id"]]
    cfg["name"] = f"batch_{sample['sample_id']}"

    # Set organism info if available
    organism = sample.get("organism", "unknown")
    cfg["organism"] = organism

    # Auto-detect whether nucleus channel is likely available
    has_nuc = False
    for tp in sample.get("timepoints", []):
        for ch_name in tp.get("channels", {}):
            if "nuc" in ch_name.lower():
                has_nuc = True
                break
    if not has_nuc:
        cfg["is_input_nuc_channel"] = False
        print(f"  [{sample['sample_id']}] No nucleus channel found, setting is_input_nuc_channel=False")

    output_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = output_dir / f"cfg_{sample['sample_id']}.yaml"
    with open(cfg_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    return cfg_path


def run_single_sample(
    cfg_path: Path,
    repo_root: Path,
    gpu_id: int,
    python_bin: str = "python",
    dry_run: bool = False,
    timeout_seconds: Optional[int] = None,
) -> RunResult:
    """Run 3_run_segmentation.py for one sample.

    Returns
    -------
    RunResult
    """
    command = [
        python_bin,
        str(repo_root / "3_run_segmentation.py"),
        "-cfg", str(cfg_path),
        "-gpu", str(gpu_id),
    ]

    if dry_run:
        print(f"[DRY-RUN] {' '.join(command)}")
        return RunResult(
            sample_id=cfg_path.stem.replace("cfg_", ""),
            returncode=0,
            runtime_seconds=0.0,
            command=command,
        )

    t_start = time.perf_counter()
    try:
        result = subprocess.run(
            command,
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return RunResult(
            sample_id=cfg_path.stem.replace("cfg_", ""),
            returncode=-1,
            runtime_seconds=timeout_seconds or 3600,
            command=command,
            stderr="Timeout expired",
        )

    runtime = time.perf_counter() - t_start
    return RunResult(
        sample_id=cfg_path.stem.replace("cfg_", ""),
        returncode=result.returncode,
        runtime_seconds=runtime,
        command=command,
        stdout=result.stdout,
        stderr=result.stderr,
    )


def run_batch(
    manifest_path: Path,
    template_config: dict,
    output_dir: Path,
    repo_root: Path,
    gpu_ids: list[int],
    python_bin: str = "python",
    sample_ids: Optional[list[str]] = None,
    dry_run: bool = False,
    timeout_per_sample: Optional[int] = None,
    log_dir: Optional[Path] = None,
) -> BatchResult:
    """Run segmentation for all samples in a manifest.

    Multi-GPU: assigns samples to GPUs round-robin.
    Currently runs samples sequentially per GPU (one process at a time).
    For true multi-GPU parallelism, launch separate processes per GPU.
    """
    manifest = load_manifest(manifest_path)

    # Filter samples
    samples_to_run = manifest.get("samples", [])
    if sample_ids:
        samples_to_run = [s for s in samples_to_run if s["sample_id"] in sample_ids]

    if not samples_to_run:
        print("No samples to process.")
        return BatchResult()

    print(f"Processing {len(samples_to_run)} samples on GPU(s): {gpu_ids}")
    if dry_run:
        print("DRY-RUN mode — commands will be printed but not executed.")

    results: list[RunResult] = []
    t_batch_start = time.perf_counter()
    log_dir = log_dir or output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Multi-GPU: launch separate subprocess pool
    if len(gpu_ids) > 1 and not dry_run:
        print(f"Multi-GPU mode: using {len(gpu_ids)} GPUs")
        # Distribute samples across GPUs
        from concurrent.futures import ThreadPoolExecutor, as_completed

        gpu_queue: dict[int, list[Path]] = {g: [] for g in gpu_ids}
        for i, sample in enumerate(samples_to_run):
            gpu_id = gpu_ids[i % len(gpu_ids)]
            sample_work_dir = output_dir / sample["sample_id"]
            cfg_path = generate_per_sample_config(
                template_config, sample, sample_work_dir
            )
            gpu_queue[gpu_id].append(cfg_path)

        # Run each GPU's queue sequentially within threads
        def process_gpu_queue(gpu_id: int, cfgs: list[Path]) -> list[RunResult]:
            gpu_results: list[RunResult] = []
            for cfg_path in cfgs:
                sample_id = cfg_path.stem.replace("cfg_", "")
                sample_log = log_dir / f"{sample_id}_gpu{gpu_id}.log"
                print(f"  [{sample_id}] GPU {gpu_id}: starting...")
                result = run_single_sample(
                    cfg_path, repo_root, gpu_id, python_bin,
                    dry_run=False, timeout_seconds=timeout_per_sample,
                )
                # Write log
                sample_log.write_text(
                    f"STDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}"
                )
                print(f"  [{sample_id}] GPU {gpu_id}: "
                      f"{'OK' if result.returncode == 0 else f'FAILED (rc={result.returncode})'} "
                      f"in {result.runtime_seconds:.1f}s")
                gpu_results.append(result)
            return gpu_results

        with ThreadPoolExecutor(max_workers=len(gpu_ids)) as executor:
            futures = {
                executor.submit(process_gpu_queue, gpu_id, cfgs): gpu_id
                for gpu_id, cfgs in gpu_queue.items()
            }
            for future in as_completed(futures):
                gpu_id = futures[future]
                gpu_results = future.result()
                results.extend(gpu_results)
    else:
        # Single GPU: process sequentially
        gpu_id = gpu_ids[0]
        for sample in samples_to_run:
            sample_work_dir = output_dir / sample["sample_id"]
            cfg_path = generate_per_sample_config(
                template_config, sample, sample_work_dir
            )
            sample_id = sample["sample_id"]
            sample_log = log_dir / f"{sample_id}_gpu{gpu_id}.log"
            print(f"  [{sample_id}] GPU {gpu_id}: starting...")
            result = run_single_sample(
                cfg_path, repo_root, gpu_id, python_bin,
                dry_run=dry_run, timeout_seconds=timeout_per_sample,
            )
            if not dry_run:
                sample_log.write_text(
                    f"STDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}"
                )
                print(f"  [{sample_id}] GPU {gpu_id}: "
                      f"{'OK' if result.returncode == 0 else f'FAILED (rc={result.returncode})'} "
                      f"in {result.runtime_seconds:.1f}s")
            results.append(result)

    batch_result = BatchResult(
        results=results,
        total_runtime_seconds=time.perf_counter() - t_batch_start,
    )

    # Summary
    print(f"\n{'='*60}")
    print(f"Batch complete: {batch_result.success_count}/{len(results)} succeeded, "
          f"{batch_result.failure_count} failed")
    print(f"Total runtime: {batch_result.total_runtime_seconds:.1f}s")
    if batch_result.failure_count > 0:
        print("Failures:")
        for r in results:
            if r.returncode != 0:
                print(f"  - {r.sample_id}: rc={r.returncode}")

    return batch_result


def main():
    parser = argparse.ArgumentParser(
        description="Batch CTransformer segmentation using manifest + template config.",
    )
    parser.add_argument(
        "--manifest", type=Path, required=True,
        help="Dataset manifest JSON.",
    )
    parser.add_argument(
        "--template-cfg", type=Path, required=True,
        help="YAML config template for 3_run_segmentation.py.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Output directory (default: derived from template's output_data_path).",
    )
    parser.add_argument(
        "--gpu", type=str, default="0",
        help="GPU IDs (comma-separated, e.g., '0,1,2').",
    )
    parser.add_argument(
        "--sample-ids", type=str, default=None,
        help="Comma-separated sample IDs to process (default: all).",
    )
    parser.add_argument(
        "--python-bin", type=str, default="python",
    )
    parser.add_argument(
        "--timeout", type=int, default=None,
        help="Timeout per sample in seconds.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print commands without running.",
    )
    parser.add_argument(
        "--log-dir", type=Path, default=None,
    )

    args = parser.parse_args()

    # Parse GPU IDs
    gpu_str = args.gpu.strip()
    if gpu_str.startswith("[") and gpu_str.endswith("]"):
        gpu_str = gpu_str[1:-1]
    gpu_ids = [int(g.strip()) for g in gpu_str.split(",") if g.strip()]
    if not gpu_ids:
        gpu_ids = [0]

    # Parse sample IDs
    sample_ids = None
    if args.sample_ids:
        sample_ids = [s.strip() for s in args.sample_ids.split(",") if s.strip()]

    # Load template
    template = load_template_config(args.template_cfg)

    # Determine output directory
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = Path(template.get("output_data_path", "./batch_output"))

    repo_root = REPO_ROOT

    run_batch(
        manifest_path=args.manifest,
        template_config=template,
        output_dir=output_dir,
        repo_root=repo_root,
        gpu_ids=gpu_ids,
        python_bin=args.python_bin,
        sample_ids=sample_ids,
        dry_run=args.dry_run,
        timeout_per_sample=args.timeout,
        log_dir=args.log_dir,
    )


if __name__ == "__main__":
    main()
