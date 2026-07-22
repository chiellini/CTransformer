#!/usr/bin/env python
"""Train-volume-calibrated plant watershed for one-shot membrane predictions."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from evaluate_arabidopsis_oneshot import (
    _contingency,
    _instance_metrics_from_contingency,
)
from generate_adaptive_plant_segcell import build_tissue_mask


REPO_ROOT = Path(__file__).resolve().parent
RAW_DIR = (
    REPO_ROOT
    / "DataSource/Other Oganism Datasets/Arabidopsis_RunDataset/ArabidopsisEmb/RawMemb"
)
GT_DIR = (
    REPO_ROOT
    / "DataSource/Other Oganism Datasets/Arabidopsis_RunDataset_Output/ArabidopsisEmb/SegCell"
)


def _load(path: Path, dtype: np.dtype) -> np.ndarray:
    return np.asanyarray(nib.load(str(path)).dataobj).astype(dtype, copy=False)


def _label_boundary(labels: np.ndarray, dilation: int = 1) -> np.ndarray:
    boundary = np.zeros(labels.shape, dtype=bool)
    for axis in range(labels.ndim):
        different = np.diff(labels, axis=axis) != 0
        before = [slice(None)] * labels.ndim
        after = [slice(None)] * labels.ndim
        before[axis] = slice(0, -1)
        after[axis] = slice(1, None)
        boundary[tuple(before)] |= different
        boundary[tuple(after)] |= different
    if dilation > 0:
        boundary = ndimage.binary_dilation(boundary, iterations=dilation)
    return boundary


def _dice(prediction: np.ndarray, target: np.ndarray) -> float:
    intersection = int(np.logical_and(prediction, target).sum())
    denominator = int(prediction.sum() + target.sum())
    return 1.0 if denominator == 0 else 2.0 * intersection / float(denominator)


def _prepare_distance(
    segmemb: np.ndarray,
    rawmemb: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the cell mask and EDT once for all marker-distance candidates."""
    membrane_mask = segmemb >= threshold
    tissue_mask, _ = build_tissue_mask(segmemb, rawmemb, membrane_mask)
    cell_mask = np.logical_and(tissue_mask, ~membrane_mask)
    cell_mask = ndimage.binary_opening(
        cell_mask, structure=np.ones((2, 2, 2), dtype=bool)
    )
    cell_mask = ndimage.binary_closing(
        cell_mask, structure=np.ones((2, 2, 2), dtype=bool)
    )
    return cell_mask, ndimage.distance_transform_edt(cell_mask)


def _watershed_labels(
    distance: np.ndarray,
    cell_mask: np.ndarray,
    min_distance: int,
) -> np.ndarray:
    coordinates = peak_local_max(
        distance,
        labels=cell_mask.astype(np.uint8),
        min_distance=min_distance,
        exclude_border=False,
    )
    markers = np.zeros(distance.shape, dtype=np.int32)
    if coordinates.size:
        markers[tuple(coordinates.T)] = np.arange(
            1, coordinates.shape[0] + 1, dtype=np.int32
        )
        markers = ndimage.label(markers > 0)[0]
    else:
        markers = ndimage.label(cell_mask)[0]
    return watershed(
        -distance,
        markers=markers,
        mask=cell_mask,
        watershed_line=True,
    ).astype(np.int32, copy=False)


def _label_neighbors(labels: np.ndarray, cell_mask: np.ndarray) -> list[dict[int, int]]:
    """Measure basin contacts without crossing the predicted membrane mask."""
    objects = ndimage.find_objects(labels)
    neighbors: list[dict[int, int]] = [{} for _ in range(len(objects) + 1)]
    structure = ndimage.generate_binary_structure(3, 1)
    for label_id, region in enumerate(objects, start=1):
        if region is None:
            continue
        expanded = tuple(
            slice(max(0, item.start - 2), min(labels.shape[axis], item.stop + 2))
            for axis, item in enumerate(region)
        )
        local_labels = labels[expanded]
        local_mask = local_labels == label_id
        grown = ndimage.binary_dilation(
            local_mask,
            structure=structure,
            iterations=2,
            mask=cell_mask[expanded],
        )
        adjacent = local_labels[np.logical_and(grown, ~local_mask)]
        adjacent = adjacent[np.logical_and(adjacent != 0, adjacent != label_id)]
        if adjacent.size:
            ids, contacts = np.unique(adjacent, return_counts=True)
            neighbors[label_id] = {
                int(other): int(contact) for other, contact in zip(ids, contacts)
            }
    return neighbors


def _label_mapping(
    counts: np.ndarray,
    min_size: int,
    mode: str,
    neighbors: list[dict[int, int]] | None = None,
) -> np.ndarray:
    """Map raw watershed IDs to retained/merged IDs; zero means removal."""
    mapping = np.arange(len(counts), dtype=np.int32)
    mapping[0] = 0
    small = np.flatnonzero(np.logical_and(counts < min_size, counts > 0))
    small = small[small != 0]
    if mode == "remove":
        mapping[small] = 0
        return mapping
    if mode != "merge":
        raise ValueError(f"Unknown small-object mode: {mode}")
    if neighbors is None:
        raise ValueError("neighbors are required for merge mode")

    large = counts >= min_size
    large[0] = False
    for label_id in small:
        candidates = [other for other in neighbors[int(label_id)] if large[other]]
        if not candidates:
            mapping[label_id] = 0
            continue
        mapping[label_id] = max(
            candidates,
            key=lambda other: (neighbors[int(label_id)][other], int(counts[other])),
        )
    return mapping


def _apply_mapping(labels: np.ndarray, mapping: np.ndarray) -> np.ndarray:
    mapped_ids = mapping[labels]
    retained = np.unique(mapped_ids)
    retained = retained[retained != 0]
    dtype = np.uint16 if len(retained) < 65535 else np.uint32
    sequential = np.zeros(len(mapping), dtype=dtype)
    sequential[retained] = np.arange(1, len(retained) + 1, dtype=dtype)
    return sequential[mapped_ids]


def _mapped_contingency(
    overlap: np.ndarray,
    pred_ids: np.ndarray,
    mapping: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate raw contingency columns after removing or merging basin IDs."""
    mapped_ids = mapping[pred_ids]
    final_ids = np.unique(mapped_ids)
    final_index = np.full(len(mapping), -1, dtype=np.int32)
    final_index[final_ids] = np.arange(len(final_ids), dtype=np.int32)
    mapped_overlap = np.zeros((overlap.shape[0], len(final_ids)), dtype=overlap.dtype)
    for source_column, mapped_id in enumerate(mapped_ids):
        mapped_overlap[:, final_index[mapped_id]] += overlap[:, source_column]
    return mapped_overlap, final_ids


def _segment(
    segmemb: np.ndarray,
    rawmemb: np.ndarray,
    threshold: float,
    min_distance: int,
    min_size: int,
    small_object_mode: str = "remove",
) -> np.ndarray:
    cell_mask, distance = _prepare_distance(segmemb, rawmemb, threshold)
    labels = _watershed_labels(distance, cell_mask, min_distance)
    counts = np.bincount(labels.ravel())
    neighbors = _label_neighbors(labels, cell_mask) if small_object_mode == "merge" else None
    mapping = _label_mapping(counts, min_size, small_object_mode, neighbors)
    return _apply_mapping(labels, mapping)


def _parse_numbers(value: str, cast) -> list:
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def _selection_key(row: dict[str, object], objective: str) -> tuple:
    pq = float(row["pq_050"])
    object_f1 = float(row["object_f1_050"])
    instance_iou = float(row["instance_iou_gt_macro"])
    count_score = -float(row["relative_count_error"])
    stable_ties = (
        count_score,
        float(row["threshold_boundary_dice"]),
        -abs(int(row["min_distance"]) - 7),
        -int(row["min_size"]),
        int(row["small_object_mode"] == "remove"),
    )
    if objective == "pq_050":
        return (pq, object_f1, instance_iou, *stable_ties)
    if objective == "object_f1_050":
        return (object_f1, pq, instance_iou, *stable_ties)
    if objective == "instance_iou_gt_macro":
        return (instance_iou, pq, object_f1, *stable_ties)
    if objective == "count":
        return (count_score, pq, object_f1, instance_iou, *stable_ties[1:])
    raise ValueError(f"Unknown selection objective: {objective}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Post-process Arabidopsis one-shot SegMemb volumes.")
    parser.add_argument("--train-id", required=True, choices=("001", "002", "003", "004"))
    parser.add_argument("--test-ids", required=True)
    parser.add_argument("--segmemb-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--gt-dir", type=Path, default=GT_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--calibration-csv", type=Path, required=True)
    parser.add_argument(
        "--threshold-candidates",
        default="128,144,160,176,192,204,216,224,232,240,248",
    )
    parser.add_argument(
        "--threshold-top-k",
        type=int,
        default=1,
        help="Jointly evaluate this many thresholds after boundary-Dice screening.",
    )
    parser.add_argument("--min-distance-candidates", default="7")
    parser.add_argument("--min-size", type=int, default=300)
    parser.add_argument(
        "--min-size-candidates",
        default="",
        help="Comma-separated sizes; overrides --min-size when non-empty.",
    )
    parser.add_argument(
        "--small-object-modes",
        default="remove",
        help="Comma-separated choices from: remove,merge.",
    )
    parser.add_argument(
        "--selection-objective",
        choices=("count", "pq_050", "object_f1_050", "instance_iou_gt_macro"),
        default="count",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    test_ids = [item.strip().zfill(3) for item in args.test_ids.split(",") if item.strip()]
    thresholds = _parse_numbers(args.threshold_candidates, float)
    min_distances = _parse_numbers(args.min_distance_candidates, int)
    min_sizes = _parse_numbers(args.min_size_candidates, int) or [args.min_size]
    small_object_modes = [item.strip() for item in args.small_object_modes.split(",") if item.strip()]
    invalid_modes = sorted(set(small_object_modes) - {"remove", "merge"})
    if invalid_modes:
        raise ValueError(f"Invalid --small-object-modes: {invalid_modes}")
    if not thresholds or not min_distances or not min_sizes or not small_object_modes:
        raise ValueError("All candidate lists must be non-empty")
    if args.threshold_top_k < 1:
        raise ValueError("--threshold-top-k must be positive")

    train_sample = f"ArabidopsisEmb_{args.train_id}"
    train_seg_path = args.segmemb_dir / f"{train_sample}_segMemb.nii.gz"
    train_raw_path = args.raw_dir / f"{train_sample}_rawMemb.nii.gz"
    train_gt_path = args.gt_dir / f"{train_sample}_segCell.nii.gz"
    train_seg = _load(train_seg_path, np.float32)
    train_raw = _load(train_raw_path, np.float32)
    train_gt = _load(train_gt_path, np.int32)
    if not (train_seg.shape == train_raw.shape == train_gt.shape):
        raise ValueError(
            f"Calibration shape mismatch: seg={train_seg.shape}, raw={train_raw.shape}, gt={train_gt.shape}"
        )

    gt_boundary = _label_boundary(train_gt, dilation=1)
    threshold_rows = [
        {"threshold": threshold, "boundary_dice": _dice(train_seg >= threshold, gt_boundary)}
        for threshold in thresholds
    ]
    ranked_thresholds = sorted(
        threshold_rows,
        key=lambda row: (row["boundary_dice"], row["threshold"]),
        reverse=True,
    )
    searched_thresholds = ranked_thresholds[: min(args.threshold_top_k, len(ranked_thresholds))]
    rank_by_threshold = {
        float(row["threshold"]): rank for rank, row in enumerate(ranked_thresholds, start=1)
    }
    gt_count = int(np.count_nonzero(np.unique(train_gt) != 0))
    grid_rows: list[dict[str, object]] = []

    for threshold_row in searched_thresholds:
        threshold = float(threshold_row["threshold"])
        print(
            f"Train {args.train_id}: prepare threshold={threshold:.1f} "
            f"(boundary Dice={threshold_row['boundary_dice']:.6f})",
            flush=True,
        )
        cell_mask, distance = _prepare_distance(train_seg, train_raw, threshold)
        for min_distance in min_distances:
            raw_labels = _watershed_labels(distance, cell_mask, min_distance)
            counts = np.bincount(raw_labels.ravel())
            overlap, gt_ids, pred_ids = _contingency(raw_labels, train_gt)
            neighbors = (
                _label_neighbors(raw_labels, cell_mask) if "merge" in small_object_modes else None
            )
            for mode in small_object_modes:
                for min_size in min_sizes:
                    mapping = _label_mapping(counts, min_size, mode, neighbors)
                    mapped_overlap, mapped_pred_ids = _mapped_contingency(
                        overlap, pred_ids, mapping
                    )
                    metrics = _instance_metrics_from_contingency(
                        mapped_overlap, gt_ids, mapped_pred_ids
                    )
                    pred_count = int(metrics["pred_cells"])
                    row = {
                        "train_id": args.train_id,
                        "threshold": threshold,
                        "threshold_boundary_dice": float(threshold_row["boundary_dice"]),
                        "threshold_rank": rank_by_threshold[threshold],
                        "min_distance": min_distance,
                        "min_size": min_size,
                        "small_object_mode": mode,
                        "pred_cells": pred_count,
                        "gt_cells": gt_count,
                        "relative_count_error": abs(pred_count - gt_count) / max(gt_count, 1),
                        "instance_iou_gt_macro": metrics["instance_iou_gt_macro"],
                        "object_precision_050": metrics["object_precision_050"],
                        "object_recall_050": metrics["object_recall_050"],
                        "object_f1_050": metrics["object_f1_050"],
                        "matched_iou_050": metrics["matched_iou_050"],
                        "pq_050": metrics["pq_050"],
                        "split_rate": metrics["split_rate"],
                        "merge_rate": metrics["merge_rate"],
                        "selection_objective": args.selection_objective,
                        "objective_value": (
                            -abs(pred_count - gt_count) / max(gt_count, 1)
                            if args.selection_objective == "count"
                            else metrics[args.selection_objective]
                        ),
                        "selected": 0,
                    }
                    grid_rows.append(row)
                    print(
                        f"  md={min_distance:2d} size={min_size:4d} mode={mode:6s}: "
                        f"PQ={float(metrics['pq_050']):.4f} "
                        f"F1={float(metrics['object_f1_050']):.4f} "
                        f"cells={pred_count}/{gt_count}",
                        flush=True,
                    )
            del raw_labels, counts, overlap
        del cell_mask, distance

    best_row = max(grid_rows, key=lambda row: _selection_key(row, args.selection_objective))
    best_row["selected"] = 1
    threshold = float(best_row["threshold"])
    min_distance = int(best_row["min_distance"])
    min_size = int(best_row["min_size"])
    small_object_mode = str(best_row["small_object_mode"])

    args.calibration_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.calibration_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(grid_rows[0].keys()))
        writer.writeheader()
        writer.writerows(grid_rows)
    print(
        f"Selected train={args.train_id}: threshold={threshold:.1f}, "
        f"min_distance={min_distance}, min_size={min_size}, mode={small_object_mode}, "
        f"PQ={float(best_row['pq_050']):.6f}, F1={float(best_row['object_f1_050']):.6f}, "
        f"cells={best_row['pred_cells']}/{gt_count}",
        flush=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, sample in enumerate(test_ids, start=1):
        sample_id = f"ArabidopsisEmb_{sample}"
        seg_path = args.segmemb_dir / f"{sample_id}_segMemb.nii.gz"
        raw_path = args.raw_dir / f"{sample_id}_rawMemb.nii.gz"
        output_path = args.output_dir / f"{sample_id}_segCell.nii.gz"
        if output_path.exists() and not args.force:
            print(f"[{index}/{len(test_ids)}] skip existing {output_path}")
            continue
        seg_img = nib.load(str(seg_path))
        segmemb = np.asanyarray(seg_img.dataobj).astype(np.float32, copy=False)
        rawmemb = _load(raw_path, np.float32)
        labels = _segment(
            segmemb,
            rawmemb,
            threshold,
            min_distance,
            min_size,
            small_object_mode,
        )
        nib.save(nib.Nifti1Image(labels, seg_img.affine, seg_img.header), str(output_path))
        pred_count = int(np.count_nonzero(np.unique(labels) != 0))
        print(f"[{index}/{len(test_ids)}] {sample_id}: cells={pred_count}; saved={output_path}")
        del segmemb, rawmemb, labels
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
