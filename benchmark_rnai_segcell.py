#!/usr/bin/env python3
"""Benchmark RNAi SegCell predictions with the CTransformer instance metrics."""

from __future__ import annotations

import argparse
import gc
import multiprocessing as mp
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, find_objects, generate_binary_structure
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parent
EMBRYO = "200122plc1lag1ip1"
METHODS = (
    "SwinUNETR_4D_Input",
    "DMFNet",
    "DMFNet_1CH",
    "DMFNet_1CH_EPOCH1000",
    "swinunet",
    "3DUNet",
    "VNet",
)
HD_DOWNSAMPLE = 2
SURFACE_STRUCTURE = generate_binary_structure(3, 1)
OVERLAP_CHUNK = 24


TIME_COLUMNS = [
    "algorithm",
    "embryo",
    "timepoint",
    "gt_cell_count",
    "pred_cell_count",
    "matched_cell_count",
    "false_negative_count",
    "false_positive_count",
    "matched_fraction",
    "dice_score",
    "iou",
    "hausdorff_distance_voxels",
    "hausdorff95_distance_voxels",
    "hausdorff_downsample_factor",
    "gt_path",
    "prediction_path",
]

CELL_COLUMNS = [
    "algorithm",
    "embryo",
    "timepoint",
    "gt_cell_label",
    "pred_cell_label",
    "matched",
    "gt_cell_voxels",
    "pred_cell_voxels",
    "intersection_voxels",
    "dice_score",
    "iou",
    "hausdorff_distance_voxels",
    "hausdorff95_distance_voxels",
    "hausdorff_convention",
]


def parse_timepoint(path: Path) -> int:
    match = re.search(r"_(\d{3})_", path.name)
    if not match:
        raise ValueError(f"Cannot parse timepoint from {path}")
    return int(match.group(1))


def index_files(folder: Path) -> dict[int, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    files = {parse_timepoint(path): path for path in folder.glob("*_segCell.nii.gz")}
    if not files:
        raise FileNotFoundError(f"No SegCell files under {folder}")
    return files


def build_jobs() -> list[dict[str, object]]:
    gt_files = index_files(
        ROOT / "DataSource/TrainingandEvaluation/evaluationRNAiembryos"
    )
    predictions = {
        method: index_files(
            ROOT / "OutputData/RNAi_output" / method / EMBRYO / "SegCell"
        )
        for method in METHODS
    }
    expected = set(gt_files)
    errors = []
    for method, files in predictions.items():
        missing = sorted(expected - set(files))
        extra = sorted(set(files) - expected)
        if missing:
            errors.append(f"{method} missing timepoints: {missing}")
        if extra:
            errors.append(f"{method} extra timepoints: {extra}")
    if errors:
        raise RuntimeError("\n".join(errors))

    return [
        {
            "embryo": EMBRYO,
            "timepoint": timepoint,
            "gt": str(gt_files[timepoint]),
            **{
                method: str(predictions[method][timepoint])
                for method in METHODS
            },
        }
        for timepoint in sorted(expected)
    ]


def foreground_labels_and_counts(volume: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels, counts = np.unique(volume, return_counts=True)
    keep = labels != 0
    return labels[keep], counts[keep].astype(np.int64, copy=False)


def overlap_matrix(
    gt: np.ndarray,
    pred: np.ndarray,
    gt_labels: np.ndarray,
    pred_labels: np.ndarray,
) -> np.ndarray:
    overlaps = np.zeros((len(gt_labels), len(pred_labels)), dtype=np.int64)
    if not len(gt_labels) or not len(pred_labels):
        return overlaps
    for start in range(0, gt.shape[0], OVERLAP_CHUNK):
        gt_chunk = gt[start : start + OVERLAP_CHUNK]
        pred_chunk = pred[start : start + OVERLAP_CHUNK]
        mask = (gt_chunk != 0) & (pred_chunk != 0)
        if not np.any(mask):
            continue
        gt_index = np.searchsorted(gt_labels, gt_chunk[mask])
        pred_index = np.searchsorted(pred_labels, pred_chunk[mask])
        encoded = gt_index.astype(np.int64) * len(pred_labels) + pred_index
        overlaps += np.bincount(
            encoded, minlength=overlaps.size
        ).reshape(overlaps.shape)
    return overlaps


def match_instances(
    overlaps: np.ndarray,
    gt_counts: np.ndarray,
    pred_counts: np.ndarray,
) -> dict[int, int]:
    if not overlaps.size:
        return {}
    unions = gt_counts[:, None] + pred_counts[None, :] - overlaps
    ious = np.divide(
        overlaps,
        unions,
        out=np.zeros_like(overlaps, dtype=float),
        where=unions > 0,
    )
    gt_indices, pred_indices = linear_sum_assignment(-ious)
    return {
        int(gt_index): int(pred_index)
        for gt_index, pred_index in zip(gt_indices, pred_indices)
        if overlaps[gt_index, pred_index] > 0
    }


def compact_downsample(volume: np.ndarray, labels: np.ndarray) -> np.ndarray:
    sampled = volume[::HD_DOWNSAMPLE, ::HD_DOWNSAMPLE, ::HD_DOWNSAMPLE]
    all_labels = np.concatenate((np.array([0], dtype=labels.dtype), labels))
    compact = np.searchsorted(all_labels, sampled)
    if not np.array_equal(all_labels[compact], sampled):
        raise ValueError("Found a label absent from the full-resolution label table")
    return compact.astype(np.int32, copy=False)


def union_slice(
    first: tuple[slice, ...],
    second: tuple[slice, ...],
    shape: tuple[int, ...],
) -> tuple[slice, ...]:
    slices = []
    for a, b, size in zip(first, second, shape):
        start = max(0, min(a.start, b.start) - 1)
        stop = min(size, max(a.stop, b.stop) + 1)
        slices.append(slice(start, stop))
    return tuple(slices)


def surface_distances(gt_mask: np.ndarray, pred_mask: np.ndarray) -> tuple[float, float]:
    gt_surface = gt_mask & ~binary_erosion(
        gt_mask, structure=SURFACE_STRUCTURE, border_value=0
    )
    pred_surface = pred_mask & ~binary_erosion(
        pred_mask, structure=SURFACE_STRUCTURE, border_value=0
    )
    gt_points = np.argwhere(gt_surface)
    pred_points = np.argwhere(pred_surface)
    if not len(gt_points) or not len(pred_points):
        return float("nan"), float("nan")

    pred_tree = cKDTree(pred_points)
    gt_to_pred = pred_tree.query(gt_points, k=1, workers=1)[0]
    gt_max = float(gt_to_pred.max())
    gt_p95 = float(np.percentile(gt_to_pred, 95))
    del pred_tree, gt_to_pred

    gt_tree = cKDTree(gt_points)
    pred_to_gt = gt_tree.query(pred_points, k=1, workers=1)[0]
    pred_max = float(pred_to_gt.max())
    pred_p95 = float(np.percentile(pred_to_gt, 95))
    return (
        HD_DOWNSAMPLE * max(gt_max, pred_max),
        HD_DOWNSAMPLE * max(gt_p95, pred_p95),
    )


def missing_cell_penalty(cell_slice: tuple[slice, ...]) -> float:
    extents = np.array(
        [max(0, axis.stop - axis.start - 1) for axis in cell_slice],
        dtype=float,
    )
    return float(HD_DOWNSAMPLE * np.linalg.norm(extents))


def evaluate_prediction(
    job: dict[str, object],
    algorithm: str,
    gt: np.ndarray,
    gt_labels: np.ndarray,
    gt_counts: np.ndarray,
    gt_compact: np.ndarray,
    gt_slices: list[tuple[slice, ...] | None],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    pred = np.asanyarray(nib.load(str(job[algorithm])).dataobj)
    if pred.shape != gt.shape:
        raise ValueError(
            f"Shape mismatch t{int(job['timepoint']):03d} {algorithm}: "
            f"GT {gt.shape}, prediction {pred.shape}"
        )

    pred_labels, pred_counts = foreground_labels_and_counts(pred)
    overlaps = overlap_matrix(gt, pred, gt_labels, pred_labels)
    matching = match_instances(overlaps, gt_counts, pred_counts)
    pred_compact = compact_downsample(pred, pred_labels)
    pred_slices = find_objects(pred_compact, max_label=len(pred_labels))

    records = []
    for gt_index, (gt_label, gt_size) in enumerate(zip(gt_labels, gt_counts)):
        gt_slice = gt_slices[gt_index]
        if gt_slice is None:
            raise ValueError(f"GT label {gt_label} disappeared after HD downsampling")
        pred_index = matching.get(gt_index)
        if pred_index is None:
            penalty = missing_cell_penalty(gt_slice)
            record = {
                "pred_cell_label": "",
                "matched": False,
                "pred_cell_voxels": 0,
                "intersection_voxels": 0,
                "dice_score": 0.0,
                "iou": 0.0,
                "hausdorff_distance_voxels": penalty,
                "hausdorff95_distance_voxels": penalty,
                "hausdorff_convention": "missing_gt_bbox_diagonal",
            }
        else:
            pred_size = int(pred_counts[pred_index])
            intersection = int(overlaps[gt_index, pred_index])
            denominator = int(gt_size) + pred_size
            union = denominator - intersection
            pred_slice = pred_slices[pred_index]
            if pred_slice is None:
                hd = missing_cell_penalty(gt_slice)
                hd95 = hd
                hausdorff_convention = "matched_prediction_absent_after_downsample"
            else:
                region = union_slice(gt_slice, pred_slice, gt_compact.shape)
                hd, hd95 = surface_distances(
                    gt_compact[region] == gt_index + 1,
                    pred_compact[region] == pred_index + 1,
                )
                hausdorff_convention = "matched_surface"
            record = {
                "pred_cell_label": int(pred_labels[pred_index]),
                "matched": True,
                "pred_cell_voxels": pred_size,
                "intersection_voxels": intersection,
                "dice_score": 2.0 * intersection / denominator,
                "iou": intersection / union,
                "hausdorff_distance_voxels": hd,
                "hausdorff95_distance_voxels": hd95,
                "hausdorff_convention": hausdorff_convention,
            }
        records.append(
            {
                "algorithm": algorithm,
                "embryo": job["embryo"],
                "timepoint": int(job["timepoint"]),
                "gt_cell_label": int(gt_label),
                "gt_cell_voxels": int(gt_size),
                **record,
            }
        )

    cell_df = pd.DataFrame(records)
    matched_count = len(matching)
    time_record = {
        "algorithm": algorithm,
        "embryo": job["embryo"],
        "timepoint": int(job["timepoint"]),
        "gt_cell_count": len(gt_labels),
        "pred_cell_count": len(pred_labels),
        "matched_cell_count": matched_count,
        "false_negative_count": len(gt_labels) - matched_count,
        "false_positive_count": len(pred_labels) - matched_count,
        "matched_fraction": matched_count / len(gt_labels) if len(gt_labels) else float("nan"),
        "dice_score": cell_df["dice_score"].mean(),
        "iou": cell_df["iou"].mean(),
        "hausdorff_distance_voxels": cell_df["hausdorff_distance_voxels"].mean(),
        "hausdorff95_distance_voxels": cell_df["hausdorff95_distance_voxels"].mean(),
        "hausdorff_downsample_factor": HD_DOWNSAMPLE,
        "gt_path": str(Path(str(job["gt"])).relative_to(ROOT)),
        "prediction_path": str(Path(str(job[algorithm])).relative_to(ROOT)),
    }
    del pred, pred_compact, overlaps
    gc.collect()
    return time_record, records


def evaluate_job(
    job: dict[str, object],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    gt = np.asanyarray(nib.load(str(job["gt"])).dataobj)
    gt_labels, gt_counts = foreground_labels_and_counts(gt)
    gt_compact = compact_downsample(gt, gt_labels)
    gt_slices = find_objects(gt_compact, max_label=len(gt_labels))
    time_records = []
    cell_records = []
    for algorithm in METHODS:
        time_record, records = evaluate_prediction(
            job, algorithm, gt, gt_labels, gt_counts, gt_compact, gt_slices
        )
        time_records.append(time_record)
        cell_records.extend(records)
    return time_records, cell_records


def write_readme(output_dir: Path) -> None:
    lines = [
        "# RNAi SegCell benchmark",
        "",
        "- Ground truth: `DataSource/TrainingandEvaluation/evaluationRNAiembryos`.",
        "- Predictions are paired one-to-one with GT labels by Hungarian maximum-IoU matching at full resolution.",
        "- Dice and IoU are macro averages over every GT cell; an unmatched GT cell receives zero.",
        "- Hausdorff and HD95 use cell surfaces sampled at 2x spacing and are reported in voxels.",
        "- An unmatched GT cell receives its downsampled bounding-box diagonal as the Hausdorff penalty.",
        "- Unmatched predictions count as false positives but are not added to the GT-cell macro average.",
        "- These conventions match `../CTransformer/benchmarking_codes/run_six_embryo_segcell_benchmark.py`.",
        "",
        "Files:",
        "- `all_metrics.csv`: one row per algorithm and timepoint.",
        "- `all_cell_metrics.csv`: one row per algorithm, timepoint, and GT cell.",
        "- `overall_summary.csv`: unweighted mean of the five timepoint-level metrics.",
        "- `overall_cell_summary.csv`: pooled macro average over every GT-cell record.",
        "- `<algorithm>_metrics.csv` and `<algorithm>_cell_metrics.csv`: per-algorithm subsets.",
    ]
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(output_dir: Path, workers: int) -> None:
    jobs = build_jobs()
    print(
        f"Evaluating {len(jobs)} timepoints x {len(METHODS)} algorithms with {workers} workers",
        flush=True,
    )
    context = mp.get_context("spawn")
    time_records = []
    cell_records = []
    with context.Pool(workers, maxtasksperchild=1) as pool:
        for index, (time_rows, cell_rows) in enumerate(
            pool.imap_unordered(evaluate_job, jobs), start=1
        ):
            time_records.extend(time_rows)
            cell_records.extend(cell_rows)
            print(f"Completed {index}/{len(jobs)} timepoints", flush=True)

    time_metrics = pd.DataFrame(time_records, columns=TIME_COLUMNS).sort_values(
        ["algorithm", "timepoint"]
    )
    cell_metrics = pd.DataFrame(cell_records, columns=CELL_COLUMNS).sort_values(
        ["algorithm", "timepoint", "gt_cell_label"]
    )
    expected_time_rows = len(jobs) * len(METHODS)
    if len(time_metrics) != expected_time_rows or time_metrics.duplicated(
        ["algorithm", "timepoint"]
    ).any():
        raise RuntimeError(f"Invalid timepoint record count: {len(time_metrics)}")
    if time_metrics[
        ["dice_score", "iou", "hausdorff_distance_voxels"]
    ].isna().any().any():
        raise RuntimeError("NaN found in required benchmark metrics")

    output_dir.mkdir(parents=True, exist_ok=True)
    time_metrics.to_csv(output_dir / "all_metrics.csv", index=False)
    cell_metrics.to_csv(output_dir / "all_cell_metrics.csv", index=False)
    for algorithm in METHODS:
        time_metrics[time_metrics["algorithm"] == algorithm].to_csv(
            output_dir / f"{algorithm}_metrics.csv", index=False
        )
        cell_metrics[cell_metrics["algorithm"] == algorithm].to_csv(
            output_dir / f"{algorithm}_cell_metrics.csv", index=False
        )

    overall = time_metrics.groupby("algorithm", sort=False).agg(
        timepoints=("timepoint", "size"),
        mean_dice=("dice_score", "mean"),
        mean_iou=("iou", "mean"),
        mean_hausdorff=("hausdorff_distance_voxels", "mean"),
        mean_hd95=("hausdorff95_distance_voxels", "mean"),
        mean_matched_fraction=("matched_fraction", "mean"),
    )
    overall.to_csv(output_dir / "overall_summary.csv")
    overall_cell = cell_metrics.groupby("algorithm", sort=False).agg(
        gt_cell_records=("gt_cell_label", "size"),
        pooled_gt_cell_dice=("dice_score", "mean"),
        pooled_gt_cell_iou=("iou", "mean"),
        pooled_gt_cell_hausdorff=("hausdorff_distance_voxels", "mean"),
        pooled_gt_cell_hd95=("hausdorff95_distance_voxels", "mean"),
    )
    overall_cell.to_csv(output_dir / "overall_cell_summary.csv")
    write_readme(output_dir)
    print(f"RNAi SegCell benchmark complete: {output_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="OutputData/RNAi_output/benchmarking_segcell",
    )
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    run(output_dir.resolve(), args.workers)


if __name__ == "__main__":
    main()
