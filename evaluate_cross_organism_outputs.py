#!/usr/bin/env python3
"""Evaluate newly processed mouse mTmG and Arabidopsis outputs.

This script intentionally writes separate cross-organism CSV files instead of
modifying the historical benchmark outputs (`results_long.csv`,
`figures_revision_draft/*`).

Metrics are lightweight and explicit:
- label/GT statistics for converted official SegCell volumes
- CTransformer SegMemb foreground statistics
- SegMemb binary Dice/Jaccard against a membrane mask derived from SegCell labels

The derived membrane mask is not a substitute for manually annotated membrane
EDT ground truth; it is a practical cross-organism sanity metric for the new
mouse/plant datasets.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage


REPO_ROOT = Path(__file__).resolve().parent
DATA_ROOT = REPO_ROOT / "DataSource" / "Other Oganism Datasets"
DEFAULT_OUTPUT_DIR = DATA_ROOT / "Evaluation_Results"
DEFAULT_MEMBRANE_THRESHOLD = 204


def rel(path: Optional[Path]) -> str:
    if path is None:
        return ""
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def load_nifti_array(path: Path) -> np.ndarray:
    img = nib.load(str(path))
    return np.asanyarray(img.dataobj)


def binary_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    pred = pred.astype(bool, copy=False)
    gt = gt.astype(bool, copy=False)
    intersection = int(np.logical_and(pred, gt).sum())
    pred_count = int(pred.sum())
    gt_count = int(gt.sum())
    union = pred_count + gt_count - intersection
    dice = (2.0 * intersection / (pred_count + gt_count)) if (pred_count + gt_count) else math.nan
    jaccard = (intersection / union) if union else math.nan
    return {
        "dice": dice,
        "jaccard": jaccard,
        "intersection_voxels": float(intersection),
        "pred_foreground_voxels": float(pred_count),
        "gt_foreground_voxels": float(gt_count),
    }


def label_boundary(labels: np.ndarray) -> np.ndarray:
    """Return voxels touching a label change, including object/background edges."""
    fg = labels > 0
    boundary = np.zeros(labels.shape, dtype=bool)
    for axis in range(labels.ndim):
        s1 = [slice(None)] * labels.ndim
        s2 = [slice(None)] * labels.ndim
        s1[axis] = slice(1, None)
        s2[axis] = slice(None, -1)
        a = tuple(s1)
        b = tuple(s2)
        changed = labels[a] != labels[b]
        touches_object = fg[a] | fg[b]
        edge = changed & touches_object
        boundary[a] |= edge
        boundary[b] |= edge
    return boundary


def add_row(
    rows: List[Dict[str, object]],
    *,
    organism: str,
    dataset: str,
    method: str,
    target: str,
    embryo_id: str,
    timepoint_or_sample: str,
    metric: str,
    value: object,
    prediction_path: Optional[Path] = None,
    ground_truth_path: Optional[Path] = None,
    status: str = "available",
    notes: str = "",
) -> None:
    rows.append(
        {
            "organism": organism,
            "dataset": dataset,
            "method": method,
            "target": target,
            "embryo_id": embryo_id,
            "timepoint_or_sample": timepoint_or_sample,
            "metric": metric,
            "value": value,
            "prediction_path": rel(prediction_path),
            "ground_truth_path": rel(ground_truth_path),
            "status": status,
            "notes": notes,
        }
    )


def evaluate_case(
    rows: List[Dict[str, object]],
    *,
    organism: str,
    dataset: str,
    embryo_id: str,
    sample_id: str,
    segmemb_path: Optional[Path],
    segcell_gt_path: Path,
    segmemb_method: str,
    segcell_method: str,
    membrane_threshold: int,
) -> None:
    labels = load_nifti_array(segcell_gt_path)
    labels = np.asarray(labels)
    gt_fg = labels > 0
    unique_labels = np.unique(labels)
    cell_count = int(len(unique_labels) - (1 if 0 in unique_labels else 0))

    shape_text = "x".join(str(int(x)) for x in labels.shape)
    add_row(rows, organism=organism, dataset=dataset, method=segcell_method, target="seg_cell",
            embryo_id=embryo_id, timepoint_or_sample=sample_id, metric="shape_zyx", value=shape_text,
            ground_truth_path=segcell_gt_path, status="gt_converted_available",
            notes="Converted official/labeled SegCell volume; not a CTransformer prediction.")
    add_row(rows, organism=organism, dataset=dataset, method=segcell_method, target="seg_cell",
            embryo_id=embryo_id, timepoint_or_sample=sample_id, metric="gt_cell_count", value=float(cell_count),
            ground_truth_path=segcell_gt_path, status="gt_converted_available")
    add_row(rows, organism=organism, dataset=dataset, method=segcell_method, target="seg_cell",
            embryo_id=embryo_id, timepoint_or_sample=sample_id, metric="gt_foreground_voxels", value=float(gt_fg.sum()),
            ground_truth_path=segcell_gt_path, status="gt_converted_available")
    add_row(rows, organism=organism, dataset=dataset, method=segcell_method, target="seg_cell",
            embryo_id=embryo_id, timepoint_or_sample=sample_id, metric="max_label", value=float(labels.max()),
            ground_truth_path=segcell_gt_path, status="gt_converted_available")

    if segmemb_path is None or not segmemb_path.exists():
        add_row(rows, organism=organism, dataset=dataset, method=segmemb_method, target="seg_memb",
                embryo_id=embryo_id, timepoint_or_sample=sample_id, metric="dice", value=math.nan,
                prediction_path=segmemb_path, ground_truth_path=segcell_gt_path, status="missing_prediction",
                notes="SegMemb prediction is missing; run CTransformer inference first.")
        return

    pred = np.asarray(load_nifti_array(segmemb_path))
    pred_mask = pred > membrane_threshold
    add_row(rows, organism=organism, dataset=dataset, method=segmemb_method, target="seg_memb",
            embryo_id=embryo_id, timepoint_or_sample=sample_id, metric="pred_min", value=float(pred.min()),
            prediction_path=segmemb_path, ground_truth_path=segcell_gt_path, status="available_predictions")
    add_row(rows, organism=organism, dataset=dataset, method=segmemb_method, target="seg_memb",
            embryo_id=embryo_id, timepoint_or_sample=sample_id, metric="pred_max", value=float(pred.max()),
            prediction_path=segmemb_path, ground_truth_path=segcell_gt_path, status="available_predictions")
    add_row(rows, organism=organism, dataset=dataset, method=segmemb_method, target="seg_memb",
            embryo_id=embryo_id, timepoint_or_sample=sample_id, metric="pred_mean", value=float(pred.mean()),
            prediction_path=segmemb_path, ground_truth_path=segcell_gt_path, status="available_predictions")

    boundary = label_boundary(labels)
    boundary_dilated = ndimage.binary_dilation(boundary, iterations=1)

    for suffix, gt_mask, note in [
        ("boundary", boundary, "GT membrane derived from label boundaries."),
        ("boundary_dilated1", boundary_dilated, "GT membrane derived from label boundaries and dilated by 1 voxel."),
    ]:
        metrics = binary_metrics(pred_mask, gt_mask)
        for metric, value in metrics.items():
            add_row(rows, organism=organism, dataset=dataset, method=segmemb_method, target="seg_memb",
                    embryo_id=embryo_id, timepoint_or_sample=sample_id, metric=f"{metric}_{suffix}", value=value,
                    prediction_path=segmemb_path, ground_truth_path=segcell_gt_path, status="available_predictions",
                    notes=f"Pred mask is SegMemb > {membrane_threshold}. {note}")


def evaluate_predicted_segcell(
    rows: List[Dict[str, object]],
    *,
    organism: str,
    dataset: str,
    embryo_id: str,
    sample_id: str,
    segcell_pred_path: Path,
    segcell_gt_path: Path,
    method: str,
) -> None:
    if not segcell_pred_path.exists():
        add_row(
            rows,
            organism=organism,
            dataset=dataset,
            method=method,
            target="seg_cell",
            embryo_id=embryo_id,
            timepoint_or_sample=sample_id,
            metric="dice",
            value=math.nan,
            prediction_path=segcell_pred_path,
            ground_truth_path=segcell_gt_path,
            status="missing_prediction",
            notes="Predicted SegCell is missing; generate it first.",
        )
        return

    pred = np.asarray(load_nifti_array(segcell_pred_path))
    gt = np.asarray(load_nifti_array(segcell_gt_path))
    pred_cells = int(np.sum(np.unique(pred) > 0))
    gt_cells = int(np.sum(np.unique(gt) > 0))
    shape_match = 1.0 if pred.shape == gt.shape else 0.0

    add_row(
        rows,
        organism=organism,
        dataset=dataset,
        method=method,
        target="seg_cell",
        embryo_id=embryo_id,
        timepoint_or_sample=sample_id,
        metric="shape_match",
        value=shape_match,
        prediction_path=segcell_pred_path,
        ground_truth_path=segcell_gt_path,
        status="predicted_vs_gt",
        notes="Predicted SegCell compared against GT SegCell shape.",
    )

    metrics = binary_metrics(pred > 0, gt > 0)
    for metric, value in metrics.items():
        add_row(
            rows,
            organism=organism,
            dataset=dataset,
            method=method,
            target="seg_cell",
            embryo_id=embryo_id,
            timepoint_or_sample=sample_id,
            metric=metric,
            value=value,
            prediction_path=segcell_pred_path,
            ground_truth_path=segcell_gt_path,
            status="predicted_vs_gt",
            notes="Predicted SegCell compared against GT SegCell as foreground masks.",
        )

    add_row(
        rows,
        organism=organism,
        dataset=dataset,
        method=method,
        target="seg_cell",
        embryo_id=embryo_id,
        timepoint_or_sample=sample_id,
        metric="pred_cell_count",
        value=float(pred_cells),
        prediction_path=segcell_pred_path,
        ground_truth_path=segcell_gt_path,
        status="predicted_vs_gt",
        notes="Label count from predicted SegCell volume.",
    )
    add_row(
        rows,
        organism=organism,
        dataset=dataset,
        method=method,
        target="seg_cell",
        embryo_id=embryo_id,
        timepoint_or_sample=sample_id,
        metric="gt_cell_count",
        value=float(gt_cells),
        prediction_path=segcell_pred_path,
        ground_truth_path=segcell_gt_path,
        status="predicted_vs_gt",
        notes="Label count from GT SegCell volume.",
    )
    add_row(
        rows,
        organism=organism,
        dataset=dataset,
        method=method,
        target="seg_cell",
        embryo_id=embryo_id,
        timepoint_or_sample=sample_id,
        metric="cell_count_diff",
        value=float(pred_cells - gt_cells),
        prediction_path=segcell_pred_path,
        ground_truth_path=segcell_gt_path,
        status="predicted_vs_gt",
        notes="Predicted minus GT label count.",
    )


def evaluate_mouse(rows: List[Dict[str, object]], threshold: int) -> None:
    base = DATA_ROOT / "Mouse_mTmG_RunDataset_Output" / "mTmGEmb"
    segmemb_dir = base / "SegMemb"
    segcell_dir = base / "SegCell"
    segcell_pred_dir = base / "SegCell_Pred"
    segcell_full_dir = base / "SegCell_Full"
    for gt_path in sorted(segcell_dir.glob("mTmGEmb_*_segCell.nii.gz")):
        sample_id = gt_path.name.split("_")[1]
        segmemb_path = segmemb_dir / f"mTmGEmb_{sample_id}_segMemb.nii.gz"
        segcell_pred_path = segcell_pred_dir / f"mTmGEmb_{sample_id}_segCell.nii.gz"
        segcell_full_path = segcell_full_dir / f"mTmGEmb_{sample_id}_segCell.nii.gz"
        evaluate_case(
            rows,
            organism="mouse",
            dataset="Mouse_mTmG",
            embryo_id="mTmGEmb",
            sample_id=sample_id,
            segmemb_path=segmemb_path,
            segcell_gt_path=gt_path,
            segmemb_method="CTransformer_sTUNETr_zero_shot_mouse",
            segcell_method="official_mouse_segmentation_tif",
            membrane_threshold=threshold,
        )
        evaluate_predicted_segcell(
            rows,
            organism="mouse",
            dataset="Mouse_mTmG",
            embryo_id="mTmGEmb",
            sample_id=sample_id,
            segcell_pred_path=segcell_pred_path,
            segcell_gt_path=gt_path,
            method="CTransformer_sTUNETr_zero_shot_mouse_predcell",
        )
        evaluate_predicted_segcell(
            rows,
            organism="mouse",
            dataset="Mouse_mTmG",
            embryo_id="mTmGEmb",
            sample_id=sample_id,
            segcell_pred_path=segcell_full_path,
            segcell_gt_path=gt_path,
            method="CTransformer_sTUNETr_zero_shot_mouse_full_watershed",
        )


def evaluate_arabidopsis(rows: List[Dict[str, object]], threshold: int) -> None:
    base = DATA_ROOT / "Arabidopsis_RunDataset_Output" / "ArabidopsisEmb"
    segmemb_dir = base / "SegMemb"
    segcell_dir = base / "SegCell"
    segcell_pred_dir = base / "SegCell_Pred"
    segcell_full_dir = base / "SegCell_Full"
    segcell_adaptive_plant_dir = base / "SegCell_AdaptivePlant"
    for gt_path in sorted(segcell_dir.glob("ArabidopsisEmb_*_segCell.nii.gz")):
        sample_id = gt_path.name.split("_")[1]
        segmemb_path = segmemb_dir / f"ArabidopsisEmb_{sample_id}_segMemb.nii.gz"
        segcell_pred_path = segcell_pred_dir / f"ArabidopsisEmb_{sample_id}_segCell.nii.gz"
        segcell_full_path = segcell_full_dir / f"ArabidopsisEmb_{sample_id}_segCell.nii.gz"
        segcell_adaptive_plant_path = segcell_adaptive_plant_dir / f"ArabidopsisEmb_{sample_id}_segCell.nii.gz"
        evaluate_case(
            rows,
            organism="arabidopsis",
            dataset="Arabidopsis_Membrane",
            embryo_id="ArabidopsisEmb",
            sample_id=sample_id,
            segmemb_path=segmemb_path,
            segcell_gt_path=gt_path,
            segmemb_method="CTransformer_sTUNETr_zero_shot_arabidopsis",
            segcell_method="arabidopsis_labeled_tif_gt",
            membrane_threshold=threshold,
        )
        evaluate_predicted_segcell(
            rows,
            organism="arabidopsis",
            dataset="Arabidopsis_Membrane",
            embryo_id="ArabidopsisEmb",
            sample_id=sample_id,
            segcell_pred_path=segcell_pred_path,
            segcell_gt_path=gt_path,
            method="CTransformer_sTUNETr_zero_shot_arabidopsis_predcell",
        )
        evaluate_predicted_segcell(
            rows,
            organism="arabidopsis",
            dataset="Arabidopsis_Membrane",
            embryo_id="ArabidopsisEmb",
            sample_id=sample_id,
            segcell_pred_path=segcell_full_path,
            segcell_gt_path=gt_path,
            method="CTransformer_sTUNETr_zero_shot_arabidopsis_full_watershed",
        )
        evaluate_predicted_segcell(
            rows,
            organism="arabidopsis",
            dataset="Arabidopsis_Membrane",
            embryo_id="ArabidopsisEmb",
            sample_id=sample_id,
            segcell_pred_path=segcell_adaptive_plant_path,
            segcell_gt_path=gt_path,
            method="CTransformer_sTUNETr_zero_shot_arabidopsis_adaptive_plant",
        )


def write_summary(df: pd.DataFrame, output_path: Path) -> None:
    numeric = df.copy()
    numeric["numeric_value"] = pd.to_numeric(numeric["value"], errors="coerce")
    summary = (
        numeric.dropna(subset=["numeric_value"])
        .groupby(["organism", "dataset", "method", "target", "metric"], dropna=False)
        .agg(
            count=("numeric_value", "count"),
            mean=("numeric_value", "mean"),
            std=("numeric_value", "std"),
            median=("numeric_value", "median"),
            min=("numeric_value", "min"),
            max=("numeric_value", "max"),
        )
        .reset_index()
    )
    summary.to_csv(output_path, index=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate mouse mTmG and Arabidopsis cross-organism outputs")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--membrane-threshold", type=int, default=DEFAULT_MEMBRANE_THRESHOLD)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []

    print("Evaluating mouse mTmG...")
    evaluate_mouse(rows, args.membrane_threshold)
    print("Evaluating Arabidopsis...")
    evaluate_arabidopsis(rows, args.membrane_threshold)

    df = pd.DataFrame(rows)
    long_path = args.output_dir / "cross_organism_results_long.csv"
    summary_path = args.output_dir / "cross_organism_summary.csv"
    df.to_csv(long_path, index=False)
    write_summary(df, summary_path)

    print(f"Wrote {len(df)} metric rows")
    print(f"Long results: {long_path}")
    print(f"Summary:      {summary_path}")
    print("Datasets:")
    print(df.groupby(["organism", "dataset", "embryo_id"]).size().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
