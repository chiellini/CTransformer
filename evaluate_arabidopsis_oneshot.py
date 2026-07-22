#!/usr/bin/env python
"""Unified volume-level evaluation for four-fold Arabidopsis one-shot experiments."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment


REPO_ROOT = Path(__file__).resolve().parent
GT_DIR = (
    REPO_ROOT
    / "DataSource/Other Oganism Datasets/Arabidopsis_RunDataset_Output/ArabidopsisEmb/SegCell"
)
DEFAULT_ROOT = REPO_ROOT / "OutputData/Arabidopsis_OneShot"
SAMPLE_IDS = ("001", "002", "003", "004")
METHODS = ("stunetr", "dmfnet_1ch", "cellpose3d")
METRIC_KEYS = (
    "binary_dice",
    "binary_iou",
    "instance_dice_gt_macro",
    "instance_iou_gt_macro",
    "object_precision_050",
    "object_recall_050",
    "object_f1_050",
    "matched_iou_050",
    "pq_050",
    "boundary_f1_tol1",
    "abs_count_error",
    "relative_count_error",
    "split_rate",
    "merge_rate",
)


def _load(path: Path) -> np.ndarray:
    return np.asanyarray(nib.load(str(path)).dataobj).astype(np.int32, copy=False)


def _binary_metrics(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    pred_fg = pred > 0
    gt_fg = gt > 0
    intersection = int(np.logical_and(pred_fg, gt_fg).sum())
    pred_sum = int(pred_fg.sum())
    gt_sum = int(gt_fg.sum())
    union = int(np.logical_or(pred_fg, gt_fg).sum())
    dice = 1.0 if pred_sum + gt_sum == 0 else 2.0 * intersection / float(pred_sum + gt_sum)
    iou = 1.0 if union == 0 else intersection / float(union)
    return float(dice), float(iou)


def _contingency(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred_ids = np.unique(pred)
    gt_ids = np.unique(gt)
    pred_lut = np.full(int(pred_ids.max()) + 1, -1, dtype=np.int32)
    gt_lut = np.full(int(gt_ids.max()) + 1, -1, dtype=np.int32)
    pred_lut[pred_ids] = np.arange(len(pred_ids), dtype=np.int32)
    gt_lut[gt_ids] = np.arange(len(gt_ids), dtype=np.int32)
    overlap = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.int64)
    for start in range(0, pred.shape[0], 8):
        pred_chunk = pred_lut[pred[start : start + 8]]
        gt_chunk = gt_lut[gt[start : start + 8]]
        flat = gt_chunk.astype(np.int64, copy=False) * len(pred_ids) + pred_chunk
        overlap += np.bincount(
            flat.ravel(), minlength=len(gt_ids) * len(pred_ids)
        ).reshape(overlap.shape)
    return overlap, gt_ids, pred_ids


def _label_boundary(labels: np.ndarray) -> np.ndarray:
    boundary = np.zeros(labels.shape, dtype=bool)
    for axis in range(labels.ndim):
        different = np.diff(labels, axis=axis) != 0
        before = [slice(None)] * labels.ndim
        after = [slice(None)] * labels.ndim
        before[axis] = slice(0, -1)
        after[axis] = slice(1, None)
        boundary[tuple(before)] |= different
        boundary[tuple(after)] |= different
    return boundary


def _boundary_f1(pred: np.ndarray, gt: np.ndarray, tolerance: int = 1) -> float:
    pred_boundary = _label_boundary(pred)
    gt_boundary = _label_boundary(gt)
    if not pred_boundary.any() and not gt_boundary.any():
        return 1.0
    if not pred_boundary.any() or not gt_boundary.any():
        return 0.0
    structure = ndimage.generate_binary_structure(3, 1)
    pred_dilated = ndimage.binary_dilation(pred_boundary, structure=structure, iterations=tolerance)
    gt_dilated = ndimage.binary_dilation(gt_boundary, structure=structure, iterations=tolerance)
    precision = float(gt_dilated[pred_boundary].mean())
    recall = float(pred_dilated[gt_boundary].mean())
    return 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)


def _instance_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float | int]:
    overlap, gt_ids, pred_ids = _contingency(pred, gt)
    return _instance_metrics_from_contingency(overlap, gt_ids, pred_ids)


def _instance_metrics_from_contingency(
    overlap: np.ndarray,
    gt_ids: np.ndarray,
    pred_ids: np.ndarray,
) -> dict[str, float | int]:
    """Compute instance metrics from a precomputed GT/prediction contingency table."""
    gt_fg = np.flatnonzero(gt_ids != 0)
    pred_fg = np.flatnonzero(pred_ids != 0)
    gt_count = int(len(gt_fg))
    pred_count = int(len(pred_fg))
    if gt_count == 0 or pred_count == 0:
        perfect = float(gt_count == pred_count)
        return {
            "instance_dice_gt_macro": perfect,
            "instance_iou_gt_macro": perfect,
            "object_precision_050": perfect,
            "object_recall_050": perfect,
            "object_f1_050": perfect,
            "matched_iou_050": perfect,
            "pq_050": perfect,
            "pred_cells": pred_count,
            "gt_cells": gt_count,
            "split_count": 0,
            "merge_count": 0,
            "split_rate": 0.0,
            "merge_rate": 0.0,
        }

    inter = overlap[np.ix_(gt_fg, pred_fg)].astype(np.float64)
    gt_size = overlap[gt_fg].sum(axis=1).astype(np.float64)[:, None]
    pred_size = overlap[:, pred_fg].sum(axis=0).astype(np.float64)[None, :]
    union = gt_size + pred_size - inter
    iou = inter / np.maximum(union, 1.0)
    dice = 2.0 * inter / np.maximum(gt_size + pred_size, 1.0)
    gt_match, pred_match = linear_sum_assignment(-iou)
    matched_iou = iou[gt_match, pred_match]
    matched_dice = dice[gt_match, pred_match]

    macro_iou = np.zeros(gt_count, dtype=np.float64)
    macro_dice = np.zeros(gt_count, dtype=np.float64)
    positive = matched_iou > 0
    macro_iou[gt_match[positive]] = matched_iou[positive]
    macro_dice[gt_match[positive]] = matched_dice[positive]

    accepted = matched_iou >= 0.5
    true_positive = int(accepted.sum())
    false_positive = pred_count - true_positive
    false_negative = gt_count - true_positive
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    object_f1 = 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)
    accepted_ious = matched_iou[accepted]
    pq_denominator = true_positive + 0.5 * false_positive + 0.5 * false_negative
    pq = float(accepted_ious.sum() / pq_denominator) if pq_denominator else 1.0

    gt_coverage = inter / np.maximum(gt_size, 1.0)
    pred_coverage = inter / np.maximum(pred_size, 1.0)
    split_count = int(((gt_coverage >= 0.1).sum(axis=1) >= 2).sum())
    merge_count = int(((pred_coverage >= 0.1).sum(axis=0) >= 2).sum())
    return {
        "instance_dice_gt_macro": float(macro_dice.mean()),
        "instance_iou_gt_macro": float(macro_iou.mean()),
        "object_precision_050": float(precision),
        "object_recall_050": float(recall),
        "object_f1_050": float(object_f1),
        "matched_iou_050": float(accepted_ious.mean()) if accepted_ious.size else 0.0,
        "pq_050": pq,
        "pred_cells": pred_count,
        "gt_cells": gt_count,
        "split_count": split_count,
        "merge_count": merge_count,
        "split_rate": split_count / max(gt_count, 1),
        "merge_rate": merge_count / max(pred_count, 1),
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate all Arabidopsis one-shot folds.")
    parser.add_argument("--experiment-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--gt-dir", type=Path, default=GT_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--methods",
        default=",".join(METHODS),
        help="Comma-separated prediction directories below each fold (default: %(default)s).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    if not methods:
        raise ValueError("--methods must contain at least one method")
    output_dir = args.output_dir or (args.experiment_root / "evaluation")
    per_case = []
    for train_id in SAMPLE_IDS:
        test_ids = [sample for sample in SAMPLE_IDS if sample != train_id]
        for method in methods:
            pred_dir = args.experiment_root / f"fold_train_{train_id}" / method / "ArabidopsisEmb/SegCell"
            for test_id in test_ids:
                sample_id = f"ArabidopsisEmb_{test_id}"
                pred_path = pred_dir / f"{sample_id}_segCell.nii.gz"
                gt_path = args.gt_dir / f"{sample_id}_segCell.nii.gz"
                if not pred_path.exists():
                    raise FileNotFoundError(f"Missing prediction: {pred_path}")
                pred = _load(pred_path)
                gt = _load(gt_path)
                if pred.shape != gt.shape:
                    raise ValueError(f"Shape mismatch for {pred_path}: pred={pred.shape}, gt={gt.shape}")
                binary_dice, binary_iou = _binary_metrics(pred, gt)
                metrics = _instance_metrics(pred, gt)
                pred_cells = int(metrics["pred_cells"])
                gt_cells = int(metrics["gt_cells"])
                row = {
                    "train_id": train_id,
                    "test_id": test_id,
                    "method": method,
                    "binary_dice": binary_dice,
                    "binary_iou": binary_iou,
                    **metrics,
                    "count_error": pred_cells - gt_cells,
                    "abs_count_error": abs(pred_cells - gt_cells),
                    "relative_count_error": abs(pred_cells - gt_cells) / max(gt_cells, 1),
                    "boundary_f1_tol1": _boundary_f1(pred, gt, tolerance=1),
                    "pred_path": str(pred_path),
                    "gt_path": str(gt_path),
                }
                per_case.append(row)
                print(
                    f"train={train_id} test={test_id} {method}: "
                    f"object_f1={row['object_f1_050']:.4f}, "
                    f"instance_iou={row['instance_iou_gt_macro']:.4f}, "
                    f"cells={pred_cells}/{gt_cells}",
                    flush=True,
                )
                del pred, gt

    per_fold = []
    for train_id in SAMPLE_IDS:
        for method in methods:
            rows = [row for row in per_case if row["train_id"] == train_id and row["method"] == method]
            summary = {"train_id": train_id, "method": method, "n_test_volumes": len(rows)}
            for key in METRIC_KEYS:
                summary[key] = float(np.mean([float(row[key]) for row in rows]))
            per_fold.append(summary)

    summary_rows = []
    for method in methods:
        rows = [row for row in per_fold if row["method"] == method]
        summary = {"method": method, "n_folds": len(rows)}
        for key in METRIC_KEYS:
            values = np.array([float(row[key]) for row in rows], dtype=np.float64)
            summary[f"{key}_mean"] = float(values.mean())
            summary[f"{key}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summary_rows.append(summary)

    _write_csv(output_dir / "per_case.csv", per_case)
    _write_csv(output_dir / "per_fold.csv", per_fold)
    _write_csv(output_dir / "summary.csv", summary_rows)
    print(f"Wrote evaluation outputs to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
