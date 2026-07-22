#!/usr/bin/env python
"""Run one-fold Cellpose3D inference and export standard SegCell filenames."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
SCRIPT = REPO_ROOT / "adaptive_methods/cellpose3d/scripts/segment_cellatlas_series_full_cellpose.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Arabidopsis one-shot Cellpose3D inference.")
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--embryo", default="ArabidopsisEmb")
    parser.add_argument("--patch-size", type=int, nargs=3, default=(64, 96, 96))
    parser.add_argument("--stride", type=int, nargs=3, default=(48, 80, 80))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fg-thresh", type=float, default=0.5)
    parser.add_argument("--flow-thresh", type=float, default=0.8)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    raw_dir = args.run_root / args.embryo / "RawMemb"
    output_dir = args.output_root / args.embryo
    command = [
        sys.executable,
        str(SCRIPT),
        "--raw-dir",
        str(raw_dir),
        "--checkpoint",
        str(args.checkpoint),
        "--out-dir",
        str(output_dir),
        "--patch-size",
        *(str(value) for value in args.patch_size),
        "--stride",
        *(str(value) for value in args.stride),
        "--fg-thresh",
        str(args.fg_thresh),
        "--flow-thresh",
        str(args.flow_thresh),
        "--fg-overlap-thresh",
        "0.5",
        "--convexity-thresh",
        "0.1",
        "--min-diam",
        "5",
        "--max-diam",
        "100",
        "--niter",
        "100",
        "--smoothing-var",
        "1",
        "--step-size",
        "1",
        "--device",
        args.device,
        "--no-cache-maps",
    ]
    if not args.force:
        command.append("--skip-existing")
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=str(REPO_ROOT), check=True)

    seg_dir = output_dir / "SegCell"
    exported = 0
    for source in sorted(seg_dir.glob("*_segCell_cellpose3d.nii.gz")):
        target = source.with_name(source.name.replace("_segCell_cellpose3d.nii.gz", "_segCell.nii.gz"))
        if target.exists() and not args.force:
            continue
        shutil.copyfile(source, target)
        exported += 1
    standard = sorted(seg_dir.glob("*_segCell.nii.gz"))
    print(f"Standard Cellpose3D outputs: {len(standard)} ({exported} exported)")
    if not standard:
        raise RuntimeError(f"No standard SegCell outputs under {seg_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
