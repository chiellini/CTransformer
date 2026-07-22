#!/usr/bin/env python
"""Evaluate DMFNet/Cellpose3D SegMemb fusion before CellAtlas watershed."""

from __future__ import annotations

import argparse
import contextlib
import csv
import multiprocessing as mp
import os
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.stats import wilcoxon

from evaluate_mouse_split10_holdout import _binary_metrics, _instance_metrics
from segmentation_utils.ProcessLib import instance_segmentation_watershed


REPO_ROOT = Path(__file__).resolve().parent
MANIFEST = REPO_ROOT / "DataSource/Other Oganism Datasets/Mouse_mTmG_FinetuneData_split10/mouse_mTmG_split10_manifest.csv"
DMF_ROOT = REPO_ROOT / "OutputData/Mouse_mTmG_DMFNet1ch_FINETUNE_split10_holdout/mTmGEmb"
CELLPOSE_ROOT = REPO_ROOT / "OutputData/Mouse_mTmG_Cellpose3D_FINETUNE_split10_holdout/mTmGEmb"
GT_DIR = REPO_ROOT / "DataSource/Other Oganism Datasets/Mouse_mTmG_RunDataset_Output/mTmGEmb/SegCell"
OUTPUT_ROOT = REPO_ROOT / "OutputData/Mouse_mTmG_SegMembFusion_split10_holdout"
BASELINE_DIRS = {
    "dmfnet_1ch": DMF_ROOT / "SegCell",
    "cellpose3d": CELLPOSE_ROOT / "SegCell",
}
FUSION_GATES = {
    "fusion_or": 0.0,
    "fusion_gate32": 32.0,
    "fusion_gate64": 64.0,
    "fusion_gate96": 96.0,
    "fusion_gate128": 128.0,
    "fusion_gate160": 160.0,
}
DMF_STRONG_THRESHOLD = 204.8
BOOTSTRAP_SAMPLES = 10_000


def _read_holdout_timepoints() -> list[str]:
    with open(MANIFEST, newline="") as handle:
        return [
            row["timepoint"]
            for row in csv.DictReader(handle)
            if row["split"] == "holdout"
        ]


def _load(path: Path) -> np.ndarray:
    return np.asanyarray(nib.load(str(path)).dataobj)


def _bootstrap_ci(
    values: np.ndarray,
    rng: np.random.Generator,
    block_length: int | None = None,
) -> tuple[float, float]:
    n = len(values)
    if block_length is None:
        indices = rng.integers(0, n, size=(BOOTSTRAP_SAMPLES, n))
    else:
        block_length = min(block_length, n)
        n_blocks = int(np.ceil(n / block_length))
        starts = rng.integers(0, n, size=(BOOTSTRAP_SAMPLES, n_blocks, 1))
        offsets = np.arange(block_length)[None, None, :]
        indices = ((starts + offsets) % n).reshape(BOOTSTRAP_SAMPLES, -1)[:, :n]
    means = values[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def _write_paired_comparisons(rows: list[dict[str, object]], path: Path) -> None:
    by_method = {}
    for row in rows:
        by_method.setdefault(str(row["method"]), {})[str(row["timepoint"])] = row
    reference = by_method["dmfnet_1ch"]
    comparison_rows = []
    for method, method_rows in by_method.items():
        if method == "dmfnet_1ch":
            continue
        timepoints = sorted(set(reference) & set(method_rows), key=int)
        dice_delta = np.asarray([
            float(method_rows[tp]["instance_dice"]) - float(reference[tp]["instance_dice"])
            for tp in timepoints
        ])
        count_mae_delta = np.asarray([
            float(method_rows[tp]["cell_count_abs_error"])
            - float(reference[tp]["cell_count_abs_error"])
            for tp in timepoints
        ])
        rng = np.random.default_rng(1024)
        iid_low, iid_high = _bootstrap_ci(dice_delta, rng)
        block_low, block_high = _bootstrap_ci(dice_delta, rng, block_length=10)
        nonzero = dice_delta[np.abs(dice_delta) > 1.0e-12]
        p_value = 1.0 if not len(nonzero) else float(wilcoxon(nonzero).pvalue)

        stage_deltas = {}
        for stage, keep in (
            ("early", lambda tp: int(tp) <= 40),
            ("middle", lambda tp: 40 < int(tp) <= 80),
            ("late", lambda tp: int(tp) > 80),
        ):
            selected = [delta for tp, delta in zip(timepoints, dice_delta) if keep(tp)]
            stage_deltas[f"{stage}_n"] = len(selected)
            stage_deltas[f"{stage}_instance_dice_delta_mean"] = (
                float(np.mean(selected)) if selected else float("nan")
            )

        comparison_rows.append({
            "reference": "dmfnet_1ch",
            "method": method,
            "n_pairs": len(timepoints),
            "instance_dice_delta_mean": float(dice_delta.mean()),
            "instance_dice_delta_median": float(np.median(dice_delta)),
            "instance_dice_wins": int((dice_delta > 1.0e-12).sum()),
            "instance_dice_ties": int((np.abs(dice_delta) <= 1.0e-12).sum()),
            "instance_dice_losses": int((dice_delta < -1.0e-12).sum()),
            "instance_dice_wilcoxon_p": p_value,
            "instance_dice_iid_bootstrap_ci_low": iid_low,
            "instance_dice_iid_bootstrap_ci_high": iid_high,
            "instance_dice_block10_ci_low": block_low,
            "instance_dice_block10_ci_high": block_high,
            "cell_count_abs_error_delta_mean": float(count_mae_delta.mean()),
            **stage_deltas,
        })

    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison_rows[0]))
        writer.writeheader()
        writer.writerows(comparison_rows)


def _paths(method: str, timepoint: str) -> tuple[Path, Path, Path, Path]:
    name = f"mTmGEmb_{timepoint}"
    return (
        DMF_ROOT / "SegMemb" / f"{name}_segMemb.nii.gz",
        CELLPOSE_ROOT / "SegMemb" / f"{name}_segMemb.nii.gz",
        OUTPUT_ROOT / method / "mTmGEmb" / "SegMemb" / f"{name}_segMemb.nii.gz",
        OUTPUT_ROOT / method / "mTmGEmb" / "SegCell" / f"{name}_segCell.nii.gz",
    )


def _run_one(job: tuple[str, str, bool]) -> tuple[str, str, str]:
    method, timepoint, force = job
    dmf_path, cellpose_path, fused_path, segcell_path = _paths(method, timepoint)
    if segcell_path.exists() and not force:
        return method, timepoint, "skipped"

    dmf_img = nib.load(str(dmf_path))
    dmf = np.asanyarray(dmf_img.dataobj)
    cellpose = _load(cellpose_path)
    if dmf.shape != cellpose.shape:
        raise ValueError(f"Shape mismatch at {timepoint}: {dmf.shape} != {cellpose.shape}")

    gate = FUSION_GATES[method]
    dmf_strong = dmf > DMF_STRONG_THRESHOLD
    cellpose_supported = (cellpose > 0) & (dmf > gate)
    fused = np.logical_or(dmf_strong, cellpose_supported).astype(np.uint16) * 256

    fused_path.parent.mkdir(parents=True, exist_ok=True)
    segcell_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(fused, dmf_img.affine, dmf_img.header), str(fused_path))

    watershed_args = {
        "is_nuc_labelled": False,
        "is_nuc_predicted": False,
        "is_nuc_predicted_and_localmin": False,
        "is_4D": False,
        "watershed_local_max_h": 1,
        "watershed_edge_cutoff": 10,
    }
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        instance_segmentation_watershed([
            str(segcell_path.parent), str(fused_path), None, watershed_args
        ])
    if not segcell_path.exists():
        raise RuntimeError(f"Watershed did not produce {segcell_path}")
    return method, timepoint, "done"


def _evaluate(methods: list[str], timepoints: list[str], suffix: str) -> None:
    rows = []
    all_dirs = dict(BASELINE_DIRS)
    all_dirs.update({
        method: OUTPUT_ROOT / method / "mTmGEmb" / "SegCell"
        for method in methods
    })
    for method, pred_dir in all_dirs.items():
        for timepoint in timepoints:
            name = f"mTmGEmb_{timepoint}_segCell.nii.gz"
            pred_path = pred_dir / name
            if not pred_path.exists():
                continue
            gt_path = GT_DIR / name
            pred = _load(pred_path)
            gt = _load(gt_path)
            binary_dice, binary_iou = _binary_metrics(pred, gt)
            instance_dice, instance_iou, pred_cells, gt_cells = _instance_metrics(pred, gt)
            rows.append({
                "method": method,
                "timepoint": timepoint,
                "pred_cells": pred_cells,
                "gt_cells": gt_cells,
                "cell_count_error": pred_cells - gt_cells,
                "cell_count_abs_error": abs(pred_cells - gt_cells),
                "binary_dice": binary_dice,
                "binary_iou": binary_iou,
                "instance_dice": instance_dice,
                "instance_iou": instance_iou,
                "pred_path": str(pred_path),
                "gt_path": str(gt_path),
            })

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    per_tp_path = OUTPUT_ROOT / f"fusion_per_timepoint_{suffix}.csv"
    with open(per_tp_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = []
    for method in all_dirs:
        selected = [row for row in rows if row["method"] == method]
        if not selected:
            continue
        summary = {"method": method, "n_timepoints": len(selected)}
        for key in (
            "binary_dice", "binary_iou", "instance_dice", "instance_iou",
            "pred_cells", "gt_cells", "cell_count_error", "cell_count_abs_error",
        ):
            summary[f"{key}_mean"] = float(np.mean([float(row[key]) for row in selected]))
        summary_rows.append(summary)

    summary_path = OUTPUT_ROOT / f"fusion_summary_{suffix}.csv"
    with open(summary_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    paired_path = OUTPUT_ROOT / f"fusion_paired_comparison_{suffix}.csv"
    _write_paired_comparisons(rows, paired_path)
    print(f"Wrote {per_tp_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {paired_path}")
    for row in summary_rows:
        print(
            f"{row['method']}: n={row['n_timepoints']}, "
            f"instance_dice={row['instance_dice_mean']:.6f}, "
            f"count_MAE={row['cell_count_abs_error_mean']:.3f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods", nargs="+", choices=sorted(FUSION_GATES),
        default=sorted(FUSION_GATES),
    )
    parser.add_argument(
        "--timepoints", nargs="+", default=None,
        help="Three-digit holdout timepoints; default evaluates all holdout timepoints.",
    )
    parser.add_argument(
        "--exclude-timepoints", nargs="+", default=None,
        help="Holdout timepoints to exclude, useful for calibration/validation splits.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--suffix", default="all")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    holdout = _read_holdout_timepoints()
    timepoints = args.timepoints or holdout
    excluded = set(args.exclude_timepoints or [])
    timepoints = [timepoint for timepoint in timepoints if timepoint not in excluded]
    invalid = sorted(set(timepoints) - set(holdout))
    if invalid:
        raise ValueError(f"Not holdout timepoints: {', '.join(invalid)}")

    jobs = [
        (method, timepoint, args.force)
        for method in args.methods
        for timepoint in timepoints
    ]
    workers = max(1, min(args.workers, len(jobs)))
    print(f"Running {len(jobs)} fusion/watershed jobs with {workers} workers")
    completed = 0
    with mp.Pool(workers) as pool:
        for method, timepoint, status in pool.imap_unordered(_run_one, jobs):
            completed += 1
            print(f"[{completed}/{len(jobs)}] {method} {timepoint}: {status}", flush=True)
    _evaluate(args.methods, timepoints, args.suffix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
