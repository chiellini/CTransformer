#!/usr/bin/env python3
"""Evaluate Cellpose3D on the five-volume RNAi SegCell benchmark."""

from __future__ import annotations

import argparse
import gc
import multiprocessing as mp
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import find_objects

from benchmark_rnai_segcell import (
    CELL_COLUMNS,
    EMBRYO,
    TIME_COLUMNS,
    compact_downsample,
    evaluate_prediction,
    foreground_labels_and_counts,
)


ROOT = Path(__file__).resolve().parent
ALGORITHM = "Cellpose3D_epoch999"
TIMEPOINTS = (82, 116, 124, 153, 173)


def build_jobs(prediction_root: Path) -> list[dict[str, object]]:
    gt_root = ROOT / "DataSource/TrainingandEvaluation/evaluationRNAiembryos"
    jobs = []
    missing = []
    for timepoint in TIMEPOINTS:
        gt_path = gt_root / f"MT_lag-1_Sample1_{timepoint:03d}_segCell.nii.gz"
        pred_path = (
            prediction_root
            / EMBRYO
            / "SegCell"
            / f"{EMBRYO}_{timepoint:03d}_segCell_cellpose3d.nii.gz"
        )
        if not gt_path.is_file():
            missing.append(str(gt_path))
        if not pred_path.is_file():
            missing.append(str(pred_path))
        jobs.append(
            {
                "embryo": EMBRYO,
                "timepoint": timepoint,
                "gt": str(gt_path),
                ALGORITHM: str(pred_path),
            }
        )
    if missing:
        raise FileNotFoundError("Missing benchmark inputs:\n" + "\n".join(missing))
    return jobs


def evaluate_job(
    job: dict[str, object],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    gt = np.asanyarray(nib.load(str(job["gt"])).dataobj)
    gt_labels, gt_counts = foreground_labels_and_counts(gt)
    gt_compact = compact_downsample(gt, gt_labels)
    gt_slices = find_objects(gt_compact, max_label=len(gt_labels))
    time_record, cell_records = evaluate_prediction(
        job,
        ALGORITHM,
        gt,
        gt_labels,
        gt_counts,
        gt_compact,
        gt_slices,
    )
    del gt, gt_compact
    gc.collect()
    return time_record, cell_records


def summarize(time_metrics: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "algorithm": ALGORITHM,
                "timepoints": len(time_metrics),
                "mean_dice": time_metrics["dice_score"].mean(),
                "mean_iou": time_metrics["iou"].mean(),
                "mean_hausdorff": time_metrics["hausdorff_distance_voxels"].mean(),
                "mean_hd95": time_metrics["hausdorff95_distance_voxels"].mean(),
                "mean_matched_fraction": time_metrics["matched_fraction"].mean(),
            }
        ]
    )


def write_readme(output_dir: Path, checkpoint: Path, prediction_root: Path) -> None:
    text = f"""# Cellpose3D RNAi SegCell benchmark

- Checkpoint: `{checkpoint}`.
- Predictions: `{prediction_root / EMBRYO / 'SegCell'}`.
- Timepoints: `{','.join(f'{value:03d}' for value in TIMEPOINTS)}`.
- Metric implementation and conventions are imported from `benchmark_rnai_segcell.py`.
- Dice and IoU use Hungarian maximum-IoU instance matching and macro averaging over GT cells.
- Hausdorff and HD95 use cell surfaces sampled at 2x spacing; distances are in voxels.
- The summary is the unweighted mean over the five timepoint-level rows.
"""
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def run(
    prediction_root: Path,
    output_dir: Path,
    checkpoint: Path,
    workers: int,
) -> None:
    jobs = build_jobs(prediction_root)
    if workers == 1:
        evaluated = map(evaluate_job, jobs)
        pool = None
    else:
        context = mp.get_context("spawn")
        pool = context.Pool(workers, maxtasksperchild=1)
        evaluated = pool.imap_unordered(evaluate_job, jobs)

    time_records = []
    cell_records = []
    try:
        for index, (time_record, records) in enumerate(evaluated, start=1):
            time_records.append(time_record)
            cell_records.extend(records)
            print(f"Completed {index}/{len(jobs)} timepoints", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    time_metrics = pd.DataFrame(time_records, columns=TIME_COLUMNS).sort_values("timepoint")
    cell_metrics = pd.DataFrame(cell_records, columns=CELL_COLUMNS).sort_values(
        ["timepoint", "gt_cell_label"]
    )
    if len(time_metrics) != len(TIMEPOINTS):
        raise RuntimeError(f"Expected {len(TIMEPOINTS)} timepoint rows, got {len(time_metrics)}")
    required = [
        "dice_score",
        "iou",
        "hausdorff_distance_voxels",
        "hausdorff95_distance_voxels",
    ]
    if time_metrics[required].isna().any().any():
        raise RuntimeError("NaN found in required Cellpose3D benchmark metrics")

    output_dir.mkdir(parents=True, exist_ok=True)
    time_metrics.to_csv(output_dir / "Cellpose3D_epoch999_metrics.csv", index=False)
    cell_metrics.to_csv(output_dir / "Cellpose3D_epoch999_cell_metrics.csv", index=False)
    summary = summarize(time_metrics)
    summary.to_csv(output_dir / "overall_summary.csv", index=False)

    pooled = pd.DataFrame(
        [
            {
                "algorithm": ALGORITHM,
                "gt_cell_records": len(cell_metrics),
                "pooled_gt_cell_dice": cell_metrics["dice_score"].mean(),
                "pooled_gt_cell_iou": cell_metrics["iou"].mean(),
                "pooled_gt_cell_hausdorff": cell_metrics[
                    "hausdorff_distance_voxels"
                ].mean(),
                "pooled_gt_cell_hd95": cell_metrics[
                    "hausdorff95_distance_voxels"
                ].mean(),
            }
        ]
    )
    pooled.to_csv(output_dir / "overall_cell_summary.csv", index=False)

    baseline_path = ROOT / "OutputData/RNAi_output/benchmarking_segcell/overall_summary.csv"
    comparison = pd.concat([pd.read_csv(baseline_path), summary], ignore_index=True)
    comparison = comparison.sort_values("mean_dice", ascending=False)
    comparison.to_csv(output_dir / "comparison_with_existing_models.csv", index=False)
    write_readme(output_dir, checkpoint, prediction_root)
    print(summary.to_string(index=False), flush=True)
    print(f"Wrote benchmark outputs to {output_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prediction-root",
        type=Path,
        default=ROOT / "OutputData/RNAi_output/Cellpose3D_epoch999",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "OutputData/RNAi_output/benchmarking_cellpose3d_epoch999",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/home/zelinli6/Cellpose3D/epoch=999.ckpt"),
    )
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    return args


def main() -> None:
    args = parse_args()
    run(
        args.prediction_root.resolve(),
        args.output.resolve(),
        args.checkpoint.resolve(),
        args.workers,
    )


if __name__ == "__main__":
    main()
