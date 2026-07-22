#!/usr/bin/env python
"""Summarize and render quick overlays for mouse fine-tune SegCell previews."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from skimage.segmentation import find_boundaries


REPO_ROOT = Path(__file__).resolve().parent
RAW_DIR = REPO_ROOT / "DataSource/Other Oganism Datasets/Mouse_mTmG_FinetuneData/run_dataset_normalized/mTmGEmb/RawMemb"
GT_DIR = REPO_ROOT / "DataSource/Other Oganism Datasets/Mouse_mTmG_RunDataset_Output/mTmGEmb/SegCell"
METHODS = {
    "dmfnet_1ch": REPO_ROOT / "OutputData/Mouse_mTmG_DMFNet1ch_FINETUNE_preview/mTmGEmb/SegCell",
    "cellpose3d": REPO_ROOT / "OutputData/Mouse_mTmG_Cellpose3D_FINETUNE_preview/mTmGEmb/SegCell",
}
OUT_DIR = REPO_ROOT / "OutputData/Mouse_mTmG_finetune_preview_overlays"


def _load(path: Path) -> np.ndarray:
    return np.asanyarray(nib.load(str(path)).dataobj)


def _metrics(pred: np.ndarray, gt: np.ndarray) -> tuple[int, int, float, float]:
    pred_bin = pred > 0
    gt_bin = gt > 0
    inter = int(np.logical_and(pred_bin, gt_bin).sum())
    pred_sum = int(pred_bin.sum())
    gt_sum = int(gt_bin.sum())
    union = int(np.logical_or(pred_bin, gt_bin).sum())
    dice = 1.0 if pred_sum + gt_sum == 0 else 2.0 * inter / float(pred_sum + gt_sum)
    iou = 1.0 if union == 0 else inter / float(union)
    return int(len(np.unique(pred)) - 1), int(len(np.unique(gt)) - 1), dice, iou


def _normalize(raw: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(raw, [2, 98])
    return np.clip((raw - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)


def _draw_overlay(raw: np.ndarray, gt: np.ndarray, pred: np.ndarray, out_path: Path, title: str) -> None:
    z = raw.shape[2] // 2
    raw_slice = _normalize(raw[:, :, z])
    gt_boundary = find_boundaries(gt[:, :, z] > 0, mode="outer")
    pred_boundary = find_boundaries(pred[:, :, z] > 0, mode="outer")

    rgb = np.repeat(raw_slice[:, :, None], 3, axis=2)
    rgb[gt_boundary, 1] = 1.0
    rgb[gt_boundary, 0] *= 0.25
    rgb[gt_boundary, 2] *= 0.25
    rgb[pred_boundary, 0] = 1.0
    rgb[pred_boundary, 2] = 1.0
    rgb[pred_boundary, 1] *= 0.25

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 5), dpi=160)
    ax.imshow(np.rot90(rgb), interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    fig.tight_layout(pad=0.1)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    preview_tps = (1, 6, 12)
    for tp in range(1, 13):
        tp_s = f"{tp:03d}"
        raw = _load(RAW_DIR / f"mTmGEmb_{tp_s}_rawMemb.nii.gz")
        gt = _load(GT_DIR / f"mTmGEmb_{tp_s}_segCell.nii.gz")
        for method, pred_dir in METHODS.items():
            pred = _load(pred_dir / f"mTmGEmb_{tp_s}_segCell.nii.gz")
            pred_cells, gt_cells, dice, iou = _metrics(pred, gt)
            rows.append({
                "method": method,
                "timepoint": tp_s,
                "pred_cells": pred_cells,
                "gt_cells": gt_cells,
                "binary_dice": f"{dice:.6f}",
                "binary_iou": f"{iou:.6f}",
            })
            if tp in preview_tps:
                _draw_overlay(
                    raw,
                    gt,
                    pred,
                    OUT_DIR / f"{method}_mTmGEmb_{tp_s}_overlay.png",
                    f"{method} mTmGEmb_{tp_s} green=GT magenta=pred",
                )

    summary_path = OUT_DIR / "mouse_finetune_preview_summary.csv"
    with open(summary_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {summary_path}")
    print(f"Wrote overlays to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
