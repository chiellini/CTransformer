#!/usr/bin/env python
"""Evaluate mouse mTmG split10 holdout SegCell predictions."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.optimize import linear_sum_assignment


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = REPO_ROOT / "DataSource/Other Oganism Datasets/Mouse_mTmG_FinetuneData_split10/mouse_mTmG_split10_manifest.csv"
DEFAULT_GT = REPO_ROOT / "DataSource/Other Oganism Datasets/Mouse_mTmG_RunDataset_Output/mTmGEmb/SegCell"
DEFAULT_OUT = REPO_ROOT / "OutputData/Mouse_mTmG_split10_holdout_accuracy"
METHODS = {
    "dmfnet_1ch": REPO_ROOT / "OutputData/Mouse_mTmG_DMFNet1ch_FINETUNE_split10_holdout/mTmGEmb/SegCell",
    "cellpose3d": REPO_ROOT / "OutputData/Mouse_mTmG_Cellpose3D_FINETUNE_split10_holdout/mTmGEmb/SegCell",
}


def _load(path: Path) -> np.ndarray:
    return np.asanyarray(nib.load(str(path)).dataobj)


def _binary_metrics(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    pred_bin = pred > 0
    gt_bin = gt > 0
    inter = int(np.logical_and(pred_bin, gt_bin).sum())
    pred_sum = int(pred_bin.sum())
    gt_sum = int(gt_bin.sum())
    union = int(np.logical_or(pred_bin, gt_bin).sum())
    dice = 1.0 if pred_sum + gt_sum == 0 else 2.0 * inter / float(pred_sum + gt_sum)
    iou = 1.0 if union == 0 else inter / float(union)
    return float(dice), float(iou)


def _instance_metrics(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, int, int]:
    pred = pred.astype(np.int64, copy=False)
    gt = gt.astype(np.int64, copy=False)
    pred_ids, pred_inv, pred_counts = np.unique(pred, return_inverse=True, return_counts=True)
    gt_ids, gt_inv, gt_counts = np.unique(gt, return_inverse=True, return_counts=True)
    pred_fg_idx = np.flatnonzero(pred_ids != 0)
    gt_fg_idx = np.flatnonzero(gt_ids != 0)
    pred_count = int(len(pred_fg_idx))
    gt_count = int(len(gt_fg_idx))
    if gt_count == 0:
        return 1.0 if pred_count == 0 else 0.0, 1.0 if pred_count == 0 else 0.0, pred_count, gt_count
    if pred_count == 0:
        return 0.0, 0.0, pred_count, gt_count

    flat = (gt_inv.astype(np.int64) * len(pred_ids) + pred_inv.astype(np.int64)).ravel()
    overlap = np.bincount(flat, minlength=len(gt_ids) * len(pred_ids)).reshape(len(gt_ids), len(pred_ids))
    inter = overlap[np.ix_(gt_fg_idx, pred_fg_idx)].astype(np.float64)
    gt_size = gt_counts[gt_fg_idx].astype(np.float64)[:, None]
    pred_size = pred_counts[pred_fg_idx].astype(np.float64)[None, :]
    iou_matrix = inter / np.maximum(gt_size + pred_size - inter, 1.0e-6)

    gt_match, pred_match = linear_sum_assignment(-iou_matrix)
    matched_by_gt = {}
    for local_gt, local_pred in zip(gt_match, pred_match):
        if iou_matrix[local_gt, local_pred] > 0:
            matched_by_gt[int(gt_ids[gt_fg_idx[local_gt]])] = int(pred_ids[pred_fg_idx[local_pred]])

    dice_values = []
    iou_values = []
    for gt_value in gt_ids[gt_fg_idx]:
        gt_value = int(gt_value)
        pred_value = matched_by_gt.get(gt_value, None)
        gt_mask = gt == gt_value
        if pred_value is None:
            pred_mask = np.zeros_like(gt_mask, dtype=bool)
        else:
            pred_mask = pred == pred_value
        hit = int(np.logical_and(gt_mask, pred_mask).sum())
        denom = int(gt_mask.sum() + pred_mask.sum())
        union = int(np.logical_or(gt_mask, pred_mask).sum())
        dice_values.append(0.0 if denom == 0 else 2.0 * hit / float(denom))
        iou_values.append(0.0 if union == 0 else hit / float(union))
    return float(np.mean(dice_values)), float(np.mean(iou_values)), pred_count, gt_count


def _read_holdout_tps(manifest_path: Path) -> list[str]:
    with open(manifest_path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [row["timepoint"] for row in rows if row["split"] == "holdout"]


def _mean(rows: list[dict[str, object]], key: str) -> float:
    vals = [float(row[key]) for row in rows]
    return float(np.mean(vals)) if vals else float("nan")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate split10 holdout mouse SegCell outputs.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--gt-dir", type=Path, default=DEFAULT_GT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    holdout_tps = _read_holdout_tps(args.manifest)
    rows = []
    missing = []
    for method, pred_dir in METHODS.items():
        for tp in holdout_tps:
            sample_id = f"mTmGEmb_{tp}"
            gt_path = args.gt_dir / f"{sample_id}_segCell.nii.gz"
            pred_path = pred_dir / f"{sample_id}_segCell.nii.gz"
            if not pred_path.exists():
                missing.append(str(pred_path))
                continue
            pred = _load(pred_path)
            gt = _load(gt_path)
            binary_dice, binary_iou = _binary_metrics(pred, gt)
            instance_dice, instance_iou, pred_cells, gt_cells = _instance_metrics(pred, gt)
            rows.append({
                "method": method,
                "timepoint": tp,
                "pred_cells": pred_cells,
                "gt_cells": gt_cells,
                "cell_count_error": pred_cells - gt_cells,
                "binary_dice": binary_dice,
                "binary_iou": binary_iou,
                "instance_dice": instance_dice,
                "instance_iou": instance_iou,
                "pred_path": str(pred_path),
                "gt_path": str(gt_path),
            })

    if missing:
        raise FileNotFoundError("Missing prediction files, first few: {}".format("; ".join(missing[:8])))

    per_tp_path = args.out_dir / "mouse_split10_holdout_per_timepoint.csv"
    with open(per_tp_path, "w", newline="") as handle:
        fieldnames = list(rows[0].keys())
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = []
    for method in METHODS:
        method_rows = [row for row in rows if row["method"] == method]
        summary_rows.append({
            "method": method,
            "n_timepoints": len(method_rows),
            "binary_dice_mean": _mean(method_rows, "binary_dice"),
            "binary_iou_mean": _mean(method_rows, "binary_iou"),
            "instance_dice_mean": _mean(method_rows, "instance_dice"),
            "instance_iou_mean": _mean(method_rows, "instance_iou"),
            "pred_cells_mean": _mean(method_rows, "pred_cells"),
            "gt_cells_mean": _mean(method_rows, "gt_cells"),
            "cell_count_error_mean": _mean(method_rows, "cell_count_error"),
        })

    summary_path = args.out_dir / "mouse_split10_holdout_summary.csv"
    with open(summary_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Holdout timepoints: {len(holdout_tps)}")
    print(f"Wrote {per_tp_path}")
    print(f"Wrote {summary_path}")
    for row in summary_rows:
        print(
            "{method}: n={n_timepoints}, binary_dice={binary_dice_mean:.6f}, "
            "instance_dice={instance_dice_mean:.6f}, pred_cells_mean={pred_cells_mean:.2f}, "
            "gt_cells_mean={gt_cells_mean:.2f}".format(**row)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
