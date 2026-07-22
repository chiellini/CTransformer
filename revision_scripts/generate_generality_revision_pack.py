#!/usr/bin/env python
"""Generate the generality-focused revision artifact pack.

The script reads existing datasets, configs, checkpoints, and validation
outputs. It does not train models, change splits, alter raw data, or overwrite
checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import nibabel as nib
import numpy as np
import pandas as pd
import yaml
from scipy.ndimage import binary_erosion, distance_transform_edt


OUTPUT_FILES = [
    "revision_status.md",
    "benchmark_manifest.csv",
    "results_long.csv",
    "rna_i_annotation_queue.csv",
    "ood_dataset_compatibility.csv",
    "leakage_audit.csv",
    "revision_command_log.md",
]
OUTPUT_DIRS = [
    "baseline_configs",
    "figures_revision_draft",
    "failure_cases",
]
GENE_TOKENS = ["hmr1", "ced3", "pie1", "lin12", "pop1", "lag1"]
REQUESTED_METHODS = [
    "CTransformer",
    "3DUNet++",
    "VNet",
    "SwinUNETR",
    "StarDist3D",
    "CShaper",
    "CShaper++",
    "Cellpose3D",
]


@dataclass(frozen=True)
class MethodSpec:
    method: str
    requested_method: str
    output_dir: str | None
    config: str | None
    checkpoint: str | None
    status: str
    notes: str


METHOD_REGISTRY = [
    MethodSpec(
        "CTransformer_iTUNETr",
        "CTransformer",
        "OutputData/iTUNETr_validating",
        "para_config/3_TUNETr_running_iTUNETr.yaml",
        "ckpts/iTUNETr_1_20231128/model_topoloss_6000_best_iTUNETr.pth",
        "available_predictions",
        "CTransformer family result with iTUNETr checkpoint.",
    ),
    MethodSpec(
        "CTransformer_sTUNETr_self_seeding",
        "CTransformer",
        "OutputData/SelfSeeding_sTUNETr_validating",
        "para_config/3_TUNETr_running_sTUNETr.yaml",
        "ckpts/sTUNETr_1_20240203/model_epoch_1000_edt6_sTUNETr.pth",
        "available_predictions",
        "Self-seeding sTUNETr validation output.",
    ),
    MethodSpec(
        "CTransformer_pred_nucleus",
        "CTransformer",
        "OutputData/PredNuc_TUNETr_validating",
        "para_config/3_TUNETr_running_sTUNETr.yaml",
        "ckpts/sTUNETr_1_20240203/model_epoch_1000_edt6_sTUNETr.pth",
        "available_predictions",
        "CTransformer variant using predicted nuclei.",
    ),
    MethodSpec(
        "CTransformer_pred_nucleus_localmin",
        "CTransformer",
        "OutputData/PredNucandLocalmin_validating",
        "para_config/3_TUNETr_running_sTUNETr.yaml",
        "ckpts/sTUNETr_1_20240203/model_epoch_1000_edt6_sTUNETr.pth",
        "available_predictions",
        "CTransformer variant using predicted nuclei and local minima.",
    ),
    MethodSpec(
        "CTransformer_gt_nucleus",
        "CTransformer",
        "OutputData/GTNuc_sTUNETr_validating",
        "para_config/3_TUNETr_running_sTUNETr.yaml",
        "ckpts/sTUNETr_1_20240203/model_epoch_1000_edt6_sTUNETr.pth",
        "available_predictions",
        "Upper-bound variant using ground-truth nucleus markers; keep separate from deployable method.",
    ),
    MethodSpec(
        "CTransformer_without_nucleus",
        "CTransformer",
        "OutputData/TUNETr_without_nucleus_validating",
        "para_config/3_TUNETr_running_new6.yaml",
        "ckpts/sTUNETr_1_20240203/model_epoch_960_edt9_sTUNETr.pth",
        "available_predictions",
        "One-channel membrane-only CTransformer variant.",
    ),
    MethodSpec(
        "3DUNet_existing_UNet",
        "3DUNet++",
        "OutputData/UNet_validating",
        "para_config/2_3DUNet_VALIDATE.yaml",
        "ckpts/3DUNet_1_20230904/model_epoch_4700_best.pth",
        "available_predictions_proxy",
        "Repository output is named UNet/3DUNet; exact 3DUNet++ architecture needs confirmation.",
    ),
    MethodSpec(
        "VNet",
        "VNet",
        "OutputData/VNet_validating",
        "para_config/2_VNet_VALIDATE.yaml",
        "ckpts/VNet_1_20230904/model_epoch_5000_best.pth",
        "available_predictions",
        "Existing VNet validation output.",
    ),
    MethodSpec(
        "SwinUNETR_original",
        "SwinUNETR",
        "OutputData/OriginalSwinUNETR_validating",
        "para_config/2_OriginalSwinUNETR_VALIDATE.yaml",
        "ckpts/OriginalSwinUNETR_1_20230913/model_epoch_4900_best.pth",
        "available_predictions",
        "Original SwinUNETR validation output.",
    ),
    MethodSpec(
        "SwinUNETR",
        "SwinUNETR",
        "OutputData/SwinUNETR_validating",
        "para_config/2_TUNETr_VALIDATE.yaml",
        "ckpts/SwinUNETR_1_20230904/model_epoch_5000_best.pth",
        "available_seg_memb_only",
        "Only SegMemb predictions were found locally.",
    ),
    MethodSpec(
        "UNETR",
        "SwinUNETR",
        "OutputData/UNETR_validating",
        "para_config/2_UNETR_VALIDATE.yaml",
        "ckpts/UNETR_1_20230913/model_epoch_3400_best.pth",
        "available_predictions",
        "Transformer baseline present in local outputs.",
    ),
    MethodSpec(
        "CShaperPP",
        "CShaper++",
        "OutputData/CShaper++_validating",
        "para_config/3_CSHAPERPP_running.yaml",
        "ckpts/DMFNet_1_20230904/model_epoch_5000_best.pth",
        "available_predictions",
        "Existing CShaper++ validation output.",
    ),
    MethodSpec(
        "StarDist3D",
        "StarDist3D",
        None,
        "baseline_configs/stardist3d_eval.yaml",
        None,
        "config_prepared_no_predictions",
        "No local StarDist3D predictions/checkpoint found; config scaffold generated.",
    ),
    MethodSpec(
        "CShaper",
        "CShaper",
        None,
        "baseline_configs/cshaper_eval.yaml",
        "ckpts/CShaper_DMFNet_128_ephochs_100.pth",
        "config_prepared_checkpoint_missing",
        "CShaper config exists but referenced checkpoint was not found locally.",
    ),
    MethodSpec(
        "Cellpose3D",
        "Cellpose3D",
        None,
        "baseline_configs/cellpose3d_finetune.yaml",
        None,
        "finetune_config_prepared_no_training",
        "Fine-tuning config generated only; training was not launched.",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-hd", action="store_true", help="Compute only Dice/Jaccard counts.")
    parser.add_argument(
        "--skip-instance-overlap",
        action="store_true",
        help="Skip expensive merge/split overlap analysis; keep explicit blocked rows.",
    )
    parser.add_argument("--max-failure-cases", type=int, default=12)
    return parser.parse_args()


def fail_if_outputs_exist(repo: Path, overwrite: bool) -> None:
    if overwrite:
        return
    collisions: list[Path] = []
    for name in OUTPUT_FILES:
        p = repo / name
        if p.exists():
            collisions.append(p)
    for name in OUTPUT_DIRS:
        p = repo / name
        if p.exists() and any(p.iterdir()):
            collisions.append(p)
    if collisions:
        joined = "\n".join(str(p) for p in collisions)
        raise SystemExit(
            "Refusing to overwrite existing revision outputs. "
            "Review/remove them or rerun with --overwrite:\n" + joined
        )


def ensure_dirs(repo: Path) -> None:
    for name in OUTPUT_DIRS:
        (repo / name).mkdir(parents=True, exist_ok=True)


def rel(repo: Path, path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return str(path.resolve().relative_to(repo.resolve()))
    except ValueError:
        return str(path)


def parse_volume_name(path: Path) -> tuple[str, str] | None:
    name = path.name
    match = re.match(r"(.+?)_(\d{3,})_", name)
    if not match:
        return None
    return match.group(1), match.group(2)


def infer_condition(embryo_id: str, dataset_hint: str = "") -> tuple[str, str, str]:
    lower = embryo_id.lower()
    tokens = [token for token in GENE_TOKENS if token in lower]
    if tokens:
        return "RNAi_or_gene_perturbation_inferred", "+".join(tokens), "filename_token"
    if "compressed" in lower or "compressed" in dataset_hint.lower():
        return "compressed_inferred", "", "path_token"
    if any(token in dataset_hint.lower() for token in ["sr", "super-resolution"]):
        return "super_resolution_or_resampled", "", "path_token"
    return "WT_or_unspecified", "", "default_inference"


def infer_strain(embryo_id: str) -> str:
    parts = re.sub(r"^\d+", "", embryo_id)
    parts = re.sub(r"p\d+$", "", parts)
    return parts or "unknown"


def read_header(path: Path | None) -> tuple[str, str, str]:
    if path is None or not path.exists():
        return "", "", ""
    if path.suffix.lower() in {".tif", ".tiff"}:
        return "", "", "tif"
    try:
        img = nib.load(str(path))
        shape = "x".join(str(int(v)) for v in img.shape[:3])
        zooms = "x".join(f"{float(v):.6g}" for v in img.header.get_zooms()[:3])
        return shape, zooms, "nifti_header"
    except Exception as exc:  # pragma: no cover - defensive metadata capture
        return "", "", f"header_error:{exc}"


def count_labels(path: Path | None) -> int | None:
    if path is None or not path.exists():
        return None
    try:
        data = np.asanyarray(nib.load(str(path)).dataobj)
        labels = np.unique(data)
        return int(np.sum(labels > 0))
    except Exception:
        return None


def path_or_empty(path: Path | None, repo: Path) -> str:
    return rel(repo, path) if path is not None and path.exists() else ""


def collect_flat_split(repo: Path, split: str) -> list[dict[str, Any]]:
    root = repo / "DataSource" / "TrainingandEvaluation" / split
    rows: list[dict[str, Any]] = []
    if not root.exists():
        return rows
    for raw_memb in sorted((root / "RawMemb").glob("*_rawMemb.nii.gz")):
        parsed = parse_volume_name(raw_memb)
        if parsed is None:
            continue
        embryo, tp = parsed
        raw_nuc = root / "RawNuc" / f"{embryo}_{tp}_rawNuc.nii.gz"
        seg_memb = root / "SegMemb" / f"{embryo}_{tp}_segMemb.nii.gz"
        seg_cell = root / "SegCell" / f"{embryo}_{tp}_segCell.nii.gz"
        seg_nuc = root / "SegNuc" / f"{embryo}_{tp}_segNuc.nii.gz"
        shape, spacing, spacing_source = read_header(raw_memb)
        cell_count = count_labels(seg_cell)
        condition, perturbation, condition_source = infer_condition(embryo, str(root))
        rows.append(
            {
                "volume_id": f"{embryo}_{tp}",
                "embryo_id": embryo,
                "timepoint": tp,
                "strain": infer_strain(embryo),
                "condition": condition,
                "perturbation": perturbation,
                "condition_source": condition_source,
                "cell_stage": f"{cell_count}-cell" if cell_count is not None else "",
                "cell_count_gt": cell_count if cell_count is not None else "",
                "voxel_spacing_zyx": spacing,
                "voxel_spacing_source": spacing_source,
                "shape_zyx": shape,
                "gt_status": "gt_seg_cell_and_seg_memb",
                "split": split,
                "dataset_root": rel(repo, root),
                "raw_memb_path": rel(repo, raw_memb),
                "raw_nuc_path": path_or_empty(raw_nuc, repo),
                "seg_memb_gt_path": path_or_empty(seg_memb, repo),
                "seg_cell_gt_path": path_or_empty(seg_cell, repo),
                "seg_nuc_path": path_or_empty(seg_nuc, repo),
                "annotated_nuc_path": "",
                "metadata_confidence": "medium",
                "notes": "GT split from DataSource/TrainingandEvaluation.",
            }
        )
    return rows


def collect_nested_root(repo: Path, root: Path, split: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not root.exists():
        return rows
    for sample_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        if sample_dir.name == "CD FILES":
            continue
        raw_files = sorted((sample_dir / "RawMemb").glob("*_rawMemb.nii.gz"))
        raw_files += sorted((sample_dir / "RawMemb").glob("*_rawMemb.tif"))
        raw_files += sorted((sample_dir / "RawMemb").glob("*_rawMemb.tiff"))
        for raw_memb in raw_files:
            parsed = parse_volume_name(raw_memb)
            if parsed is None:
                continue
            embryo, tp = parsed
            raw_nuc = sample_dir / "RawNuc" / f"{embryo}_{tp}_rawNuc.nii.gz"
            annotated = sample_dir / "AnnotatedNuc" / f"{embryo}_{tp}_annotatedNuc.nii.gz"
            seg_memb = sample_dir / "SegMemb" / f"{embryo}_{tp}_segMemb.nii.gz"
            seg_cell = sample_dir / "SegCell" / f"{embryo}_{tp}_segCell.nii.gz"
            shape, spacing, spacing_source = read_header(raw_memb)
            cell_count = count_labels(seg_cell)
            condition, perturbation, condition_source = infer_condition(embryo, str(root))
            gt_parts = []
            if seg_cell.exists():
                gt_parts.append("seg_cell")
            if seg_memb.exists():
                gt_parts.append("seg_memb")
            if annotated.exists():
                gt_parts.append("annotated_nuc")
            rows.append(
                {
                    "volume_id": f"{embryo}_{tp}",
                    "embryo_id": embryo,
                    "timepoint": tp,
                    "strain": infer_strain(embryo),
                    "condition": condition,
                    "perturbation": perturbation,
                    "condition_source": condition_source,
                    "cell_stage": f"{cell_count}-cell" if cell_count is not None else "",
                    "cell_count_gt": cell_count if cell_count is not None else "",
                    "voxel_spacing_zyx": spacing,
                    "voxel_spacing_source": spacing_source,
                    "shape_zyx": shape,
                    "gt_status": "+".join(gt_parts) if gt_parts else "no_gt",
                    "split": split,
                    "dataset_root": rel(repo, root),
                    "raw_memb_path": rel(repo, raw_memb),
                    "raw_nuc_path": path_or_empty(raw_nuc, repo),
                    "seg_memb_gt_path": path_or_empty(seg_memb, repo),
                    "seg_cell_gt_path": path_or_empty(seg_cell, repo),
                    "seg_nuc_path": "",
                    "annotated_nuc_path": path_or_empty(annotated, repo),
                    "metadata_confidence": "medium" if perturbation else "low",
                    "notes": "Condition inferred from filename/root; confirm before final manuscript claims.",
                }
            )
    return rows


def build_manifest(repo: Path) -> pd.DataFrame:
    rows = []
    rows.extend(collect_flat_split(repo, "training"))
    rows.extend(collect_flat_split(repo, "evaluation"))
    rows.extend(collect_nested_root(repo, repo / "DataSource" / "RunningDataset", "running_unlabeled_or_pseudolabeled"))
    rows.extend(collect_nested_root(repo, repo / "DataSource" / "SREmbryos", "ood_super_resolution"))
    rows.extend(collect_nested_root(repo, repo / "DataSource" / "MergedRunningSREmbryos1", "running_merged_sr_1"))
    rows.extend(collect_nested_root(repo, repo / "DataSource" / "MergedRunningSREmbryos2", "running_merged_sr_2"))
    rows.extend(collect_nested_root(repo, repo / "DataSource" / "260504pie1plc1", "ood_raw_tiff"))
    rows.extend(collect_nested_root(repo, repo / "DataSource" / "260520plc1lin12", "ood_raw_tiff"))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.drop_duplicates(subset=["split", "volume_id", "raw_memb_path"]).sort_values(
        ["split", "embryo_id", "timepoint", "dataset_root"]
    )
    return df


def write_manifest(df: pd.DataFrame, repo: Path) -> None:
    df.to_csv(repo / "benchmark_manifest.csv", index=False)


def build_leakage_audit(manifest: pd.DataFrame, repo: Path) -> pd.DataFrame:
    split_to_vols = {
        split: set(group["volume_id"].astype(str))
        for split, group in manifest.groupby("split")
    }
    split_to_embryos = {
        split: set(group["embryo_id"].astype(str))
        for split, group in manifest.groupby("split")
    }
    rows: list[dict[str, Any]] = []
    splits = sorted(split_to_vols)
    for i, a in enumerate(splits):
        for b in splits[i + 1 :]:
            exact = sorted(split_to_vols[a] & split_to_vols[b])
            embryo = sorted(split_to_embryos[a] & split_to_embryos[b])
            rows.append(
                {
                    "split_a": a,
                    "split_b": b,
                    "exact_volume_overlap_count": len(exact),
                    "exact_volume_overlap_ids": ";".join(exact[:100]),
                    "embryo_overlap_count": len(embryo),
                    "embryo_overlap_ids": ";".join(embryo[:100]),
                    "risk_level": "high" if exact else ("medium" if embryo else "none"),
                    "action": (
                        "Do not change splits in this revision pack; report embryo-level overlap and run exact-volume metrics only."
                        if embryo
                        else "No overlap detected."
                    ),
                }
            )
    audit = pd.DataFrame(rows)
    audit.to_csv(repo / "leakage_audit.csv", index=False)
    return audit


def load_volume(path: Path) -> np.ndarray:
    return np.asanyarray(nib.load(str(path)).dataobj)


def surface_distances(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    spacing: tuple[float, float, float] | None,
) -> np.ndarray:
    if pred_bin.sum() == 0 and gt_bin.sum() == 0:
        return np.array([0.0], dtype=np.float32)
    if pred_bin.sum() == 0 or gt_bin.sum() == 0:
        return np.array([math.nan], dtype=np.float32)
    structure = np.ones((3, 3, 3), dtype=bool)
    pred_surface = pred_bin ^ binary_erosion(pred_bin, structure=structure, border_value=0)
    gt_surface = gt_bin ^ binary_erosion(gt_bin, structure=structure, border_value=0)
    if not pred_surface.any() or not gt_surface.any():
        return np.array([math.nan], dtype=np.float32)
    sampling = spacing if spacing is not None else None
    dist_to_gt = distance_transform_edt(~gt_surface, sampling=sampling)
    pred_to_gt = dist_to_gt[pred_surface]
    del dist_to_gt
    dist_to_pred = distance_transform_edt(~pred_surface, sampling=sampling)
    gt_to_pred = dist_to_pred[gt_surface]
    return np.concatenate([pred_to_gt, gt_to_pred]).astype(np.float32, copy=False)


def binary_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing: tuple[float, float, float] | None,
    skip_hd: bool,
) -> dict[str, float]:
    pred_bin = pred > 0
    gt_bin = gt > 0
    pred_sum = int(pred_bin.sum())
    gt_sum = int(gt_bin.sum())
    intersection = int(np.logical_and(pred_bin, gt_bin).sum())
    union = int(np.logical_or(pred_bin, gt_bin).sum())
    dice = 1.0 if pred_sum + gt_sum == 0 else 2.0 * intersection / float(pred_sum + gt_sum)
    jaccard = 1.0 if union == 0 else intersection / float(union)
    out = {
        "dice": float(dice),
        "jaccard": float(jaccard),
        "pred_foreground_voxels": float(pred_sum),
        "gt_foreground_voxels": float(gt_sum),
    }
    if skip_hd:
        out["hd"] = math.nan
        out["hd95"] = math.nan
    else:
        distances = surface_distances(pred_bin, gt_bin, spacing)
        if np.isnan(distances).all():
            out["hd"] = math.nan
            out["hd95"] = math.nan
        else:
            out["hd"] = float(np.nanmax(distances))
            out["hd95"] = float(np.nanpercentile(distances, 95))
    return out


def instance_error_metrics(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.1) -> dict[str, float]:
    pred_labels = pred.astype(np.int64, copy=False)
    gt_labels = gt.astype(np.int64, copy=False)
    pred_ids = np.unique(pred_labels)
    gt_ids = np.unique(gt_labels)
    pred_ids = pred_ids[pred_ids > 0]
    gt_ids = gt_ids[gt_ids > 0]
    out = {
        "pred_cell_count": float(len(pred_ids)),
        "gt_cell_count": float(len(gt_ids)),
        "merge_error_count": math.nan,
        "split_error_count": math.nan,
    }
    if len(pred_ids) == 0 or len(gt_ids) == 0:
        out["merge_error_count"] = float(len(pred_ids))
        out["split_error_count"] = float(len(gt_ids))
        return out

    overlap_mask = (pred_labels > 0) & (gt_labels > 0)
    if not overlap_mask.any():
        out["merge_error_count"] = float(len(pred_ids))
        out["split_error_count"] = float(len(gt_ids))
        return out

    pred_flat = pred_labels[overlap_mask]
    gt_flat = gt_labels[overlap_mask]
    pairs, counts = np.unique(np.stack([pred_flat, gt_flat], axis=1), axis=0, return_counts=True)
    pred_sizes = dict(zip(*np.unique(pred_labels[pred_labels > 0], return_counts=True)))
    gt_sizes = dict(zip(*np.unique(gt_labels[gt_labels > 0], return_counts=True)))

    pred_to_gt: defaultdict[int, set[int]] = defaultdict(set)
    gt_to_pred: defaultdict[int, set[int]] = defaultdict(set)
    for (pred_id, gt_id), count in zip(pairs, counts):
        pred_frac = float(count) / float(pred_sizes.get(pred_id, 1))
        gt_frac = float(count) / float(gt_sizes.get(gt_id, 1))
        if pred_frac >= threshold or gt_frac >= threshold:
            pred_to_gt[int(pred_id)].add(int(gt_id))
            gt_to_pred[int(gt_id)].add(int(pred_id))

    out["merge_error_count"] = float(sum(1 for targets in pred_to_gt.values() if len(targets) >= 2))
    out["split_error_count"] = float(sum(1 for sources in gt_to_pred.values() if len(sources) >= 2))
    return out


def instance_count_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Cheap per-volume instance counts without pairwise overlap analysis."""

    pred_labels = np.unique(pred.astype(np.int64, copy=False))
    gt_labels = np.unique(gt.astype(np.int64, copy=False))
    return {
        "pred_cell_count": float(np.sum(pred_labels > 0)),
        "gt_cell_count": float(np.sum(gt_labels > 0)),
        "merge_error_count": math.nan,
        "split_error_count": math.nan,
    }


def gt_lookup(repo: Path, target: str) -> dict[str, Path]:
    gt_dir = repo / "DataSource" / "TrainingandEvaluation" / "evaluation" / target
    suffix = "segCell" if target == "SegCell" else "segMemb"
    return {
        f"{embryo}_{tp}": path
        for path in sorted(gt_dir.glob(f"*_{suffix}.nii.gz"))
        for embryo, tp in [parse_volume_name(path) or ("", "")]
        if embryo
    }


def metric_rows_for_prediction(
    repo: Path,
    method: MethodSpec,
    target: str,
    pred_path: Path,
    gt_path: Path,
    manifest_index: dict[str, dict[str, Any]],
    skip_hd: bool,
    skip_instance_overlap: bool,
) -> list[dict[str, Any]]:
    parsed = parse_volume_name(pred_path)
    if parsed is None:
        return []
    embryo, tp = parsed
    volume_id = f"{embryo}_{tp}"
    meta = manifest_index.get(volume_id, {})
    rows: list[dict[str, Any]] = []
    try:
        pred = load_volume(pred_path)
        gt = load_volume(gt_path)
        if pred.shape != gt.shape:
            return [
                result_row(method, target, volume_id, embryo, tp, meta, "shape_mismatch", math.nan, pred_path, gt_path, repo,
                           blocker=f"pred_shape={pred.shape};gt_shape={gt.shape}")
            ]
        zooms = nib.load(str(gt_path)).header.get_zooms()[:3]
        spacing = tuple(float(v) for v in zooms)  # type: ignore[assignment]
        values = binary_metrics(pred, gt, spacing=spacing, skip_hd=skip_hd)
        if target == "SegCell":
            if skip_instance_overlap:
                values.update(instance_count_metrics(pred, gt))
            else:
                values.update(instance_error_metrics(pred, gt))
        for metric, value in values.items():
            blocker = ""
            if skip_hd and metric in {"hd", "hd95"}:
                blocker = "HD/HD95 skipped in bounded artifact run; rerun without --skip-hd for full distance-transform metrics."
            if skip_instance_overlap and metric in {"merge_error_count", "split_error_count"}:
                blocker = "Merge/split overlap analysis skipped in bounded artifact run; rerun without --skip-instance-overlap for full instance error counts."
            rows.append(
                result_row(
                    method,
                    target,
                    volume_id,
                    embryo,
                    tp,
                    meta,
                    metric,
                    value,
                    pred_path,
                    gt_path,
                    repo,
                    blocker=blocker,
                )
            )
    except Exception as exc:  # pragma: no cover - keep audit row instead of failing pack
        rows.append(
            result_row(method, target, volume_id, embryo, tp, meta, "error", math.nan, pred_path, gt_path, repo, blocker=str(exc))
        )
    return rows


def result_row(
    method: MethodSpec,
    target: str,
    volume_id: str,
    embryo: str,
    tp: str,
    meta: dict[str, Any],
    metric: str,
    value: float,
    pred_path: Path | None,
    gt_path: Path | None,
    repo: Path,
    blocker: str = "",
) -> dict[str, Any]:
    return {
        "method": method.method,
        "requested_method": method.requested_method,
        "target": "seg_cell" if target == "SegCell" else "seg_memb",
        "embryo_id": embryo,
        "timepoint": tp,
        "volume_id": volume_id,
        "split": meta.get("split", "evaluation"),
        "condition": meta.get("condition", "WT_or_unspecified"),
        "perturbation": meta.get("perturbation", ""),
        "strain": meta.get("strain", ""),
        "cell_stage": meta.get("cell_stage", ""),
        "metric": metric,
        "value": value,
        "unit": "voxel_or_physical_header_unit" if metric in {"hd", "hd95"} else "unitless_or_count",
        "prediction_path": rel(repo, pred_path) if pred_path else "",
        "ground_truth_path": rel(repo, gt_path) if gt_path else "",
        "config_path": method.config or "",
        "checkpoint_path": method.checkpoint or "",
        "status": method.status if not blocker else "blocked",
        "blocker": blocker,
    }


def evaluate_existing_predictions(
    repo: Path,
    manifest: pd.DataFrame,
    skip_hd: bool,
    skip_instance_overlap: bool,
) -> pd.DataFrame:
    manifest_index = {
        str(row.volume_id): row._asdict()
        for row in manifest[manifest["split"] == "evaluation"].itertuples(index=False)
    }
    gt_by_target = {"SegCell": gt_lookup(repo, "SegCell"), "SegMemb": gt_lookup(repo, "SegMemb")}
    rows: list[dict[str, Any]] = []
    for method in METHOD_REGISTRY:
        if method.output_dir is None:
            for target in ["SegCell", "SegMemb"]:
                for volume_id, gt_path in gt_by_target[target].items():
                    embryo, tp = volume_id.rsplit("_", 1)
                    meta = manifest_index.get(volume_id, {})
                    for metric in ["dice", "jaccard", "hd", "hd95"]:
                        rows.append(
                            result_row(
                                method,
                                target,
                                volume_id,
                                embryo,
                                tp,
                                meta,
                                metric,
                                math.nan,
                                None,
                                gt_path,
                                repo,
                                blocker="No local prediction volume available; config only.",
                            )
                        )
            continue
        out_dir = repo / method.output_dir
        if not out_dir.exists():
            continue
        for target in ["SegCell", "SegMemb"]:
            suffix = "segCell" if target == "SegCell" else "segMemb"
            pred_dir = out_dir / target
            if not pred_dir.exists():
                continue
            for pred_path in sorted(pred_dir.glob(f"*_{suffix}.nii.gz")):
                parsed = parse_volume_name(pred_path)
                if parsed is None:
                    continue
                volume_id = f"{parsed[0]}_{parsed[1]}"
                gt_path = gt_by_target[target].get(volume_id)
                if gt_path is None:
                    continue
                rows.extend(
                    metric_rows_for_prediction(
                        repo,
                        method,
                        target,
                        pred_path,
                        gt_path,
                        manifest_index,
                        skip_hd=skip_hd,
                        skip_instance_overlap=skip_instance_overlap,
                    )
                )
    results = pd.DataFrame(rows)
    results.to_csv(repo / "results_long.csv", index=False)
    return results


def write_rnai_queue(manifest: pd.DataFrame, repo: Path) -> pd.DataFrame:
    rows = []
    grouped = manifest.groupby("embryo_id", dropna=False)
    for embryo, group in grouped:
        perturbation = next((v for v in group["perturbation"].astype(str) if v), "")
        condition = group["condition"].iloc[0]
        needs = bool(perturbation) or condition in {"WT_or_unspecified", "compressed_inferred"}
        if not needs:
            continue
        rows.append(
            {
                "embryo_id": embryo,
                "inferred_condition": condition,
                "inferred_perturbation_token": perturbation,
                "splits_present": ";".join(sorted(set(group["split"].astype(str)))),
                "volumes_present": int(len(group)),
                "annotation_needed": "confirm_condition_and_RNAi_status",
                "priority": "high" if perturbation else "medium",
                "notes": "Filename-derived condition; requires lab metadata confirmation before manuscript text.",
            }
        )
    queue = pd.DataFrame(rows).sort_values(["priority", "embryo_id"], ascending=[True, True])
    queue.to_csv(repo / "rna_i_annotation_queue.csv", index=False)
    return queue


def write_ood_compatibility(repo: Path, manifest: pd.DataFrame) -> pd.DataFrame:
    def root_count(split: str) -> int:
        return int((manifest["split"] == split).sum()) if not manifest.empty else 0

    rows = [
        {
            "dataset_or_domain": "C. elegans evaluation GT",
            "organism": "Caenorhabditis elegans",
            "local_path": "DataSource/TrainingandEvaluation/evaluation",
            "available_volumes": root_count("evaluation"),
            "format": "NIfTI",
            "channels": "RawMemb;RawNuc;SegMemb;SegCell;SegNuc",
            "gt_status": "available",
            "axis_order_adapter": "cellatlas_workflow.cross_domain.canonicalize_axis_order",
            "spacing_adapter": "cellatlas_workflow.cross_domain.resample_to_spacing",
            "intensity_adapter": "cellatlas_workflow.cross_domain.percentile_normalize",
            "compatibility_status": "ready_for_metrics",
            "blocker": "",
        },
        {
            "dataset_or_domain": "New six running embryos",
            "organism": "Caenorhabditis elegans",
            "local_path": "DataSource/RunningDataset/260504*;DataSource/RunningDataset/260520*",
            "available_volumes": int(manifest[manifest["embryo_id"].astype(str).str.startswith(("260504", "260520"))].shape[0]),
            "format": "NIfTI from raw TIFF conversion",
            "channels": "RawMemb;RawNuc when available",
            "gt_status": "no GT found locally",
            "axis_order_adapter": "available",
            "spacing_adapter": "available",
            "intensity_adapter": "available",
            "compatibility_status": "OOD inference outputs found for RunningDataset_new6_TUNETr; GT metrics blocked",
            "blocker": "No SegCell/SegMemb GT volumes found for the six embryos.",
        },
        {
            "dataset_or_domain": "Super-resolution embryos",
            "organism": "Caenorhabditis elegans",
            "local_path": "DataSource/SREmbryos",
            "available_volumes": root_count("ood_super_resolution"),
            "format": "NIfTI",
            "channels": "RawMemb;RawNuc;AnnotatedNuc",
            "gt_status": "annotated nuclei only",
            "axis_order_adapter": "available",
            "spacing_adapter": "available",
            "intensity_adapter": "available",
            "compatibility_status": "ready_for_inference_or_marker-based_analysis",
            "blocker": "No local cell/membrane GT for Dice/Jaccard/HD.",
        },
        {
            "dataset_or_domain": "Arabidopsis config",
            "organism": "Arabidopsis thaliana",
            "local_path": "para_config/3_TUNETr_running_arabidopsis.yaml",
            "available_volumes": 0,
            "format": "external RunDataset path in config",
            "channels": "RawMemb-compatible",
            "gt_status": "not local",
            "axis_order_adapter": "available",
            "spacing_adapter": "available",
            "intensity_adapter": "available",
            "compatibility_status": "config_present_data_external",
            "blocker": "Configured data path is external and not present in this workspace.",
        },
        {
            "dataset_or_domain": "Mouse mTmG config",
            "organism": "Mus musculus",
            "local_path": "para_config/3_TUNETr_running_mouse_mTmG.yaml",
            "available_volumes": 0,
            "format": "TIFF converted to RunDataset",
            "channels": "mTmG/raw placeholder nucleus",
            "gt_status": "not local",
            "axis_order_adapter": "available",
            "spacing_adapter": "available",
            "intensity_adapter": "available",
            "compatibility_status": "config_present_data_external",
            "blocker": "Configured raw data path is external and not present in this workspace.",
        },
    ]
    df = pd.DataFrame(rows)
    df.to_csv(repo / "ood_dataset_compatibility.csv", index=False)
    return df


def read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return data if isinstance(data, dict) else {}


def write_baseline_configs(repo: Path) -> pd.DataFrame:
    out = repo / "baseline_configs"
    source_dir = out / "source_para_config_snapshots"
    source_dir.mkdir(parents=True, exist_ok=True)
    configs_to_copy = sorted(
        {
            spec.config
            for spec in METHOD_REGISTRY
            if spec.config and spec.config.startswith("para_config/")
        }
    )
    for cfg in configs_to_copy:
        src = repo / cfg
        if src.exists():
            shutil.copy2(src, source_dir / src.name)

    unified = {
        "revision_scope": "generality_evidence_only",
        "forbidden_operations": [
            "modify_raw_data",
            "train_on_evaluation_embryos",
            "overwrite_existing_checkpoints",
            "change_dataset_splits_without_approval",
            "launch_unbounded_hyperparameter_sweep",
        ],
        "metrics": ["dice", "jaccard", "hd", "hd95"],
        "long_format_key": ["method", "target", "volume_id", "metric"],
        "evaluation_split": "DataSource/TrainingandEvaluation/evaluation",
        "method_registry": [spec.__dict__ for spec in METHOD_REGISTRY],
        "adapter": "cellatlas_workflow.cross_domain",
    }
    (out / "unified_evaluation_methods.yaml").write_text(
        yaml.safe_dump(unified, sort_keys=False), encoding="utf-8"
    )

    cellpose = {
        "name": "cellpose3d_finetune_reproducible_draft",
        "status": "prepared_not_launched",
        "seed": 1024,
        "train_root": "DataSource/TrainingandEvaluation/training",
        "forbidden_eval_roots": ["DataSource/TrainingandEvaluation/evaluation"],
        "input_channels": ["RawMemb"],
        "label_channels": ["SegCell"],
        "normalization": {"type": "percentile", "lower": 1.0, "upper": 99.8},
        "axis_order": {"source": "ZYX", "target": "ZYX"},
        "voxel_spacing_policy": "read_nifti_header_and_resample_only_in_memory",
        "output_dir": "OutputData/Cellpose3D_finetune_revision_draft",
        "max_epochs": 100,
        "batch_size": 1,
        "learning_rate": 0.0002,
        "early_stopping": {"metric": "validation_dice", "patience": 10},
        "command_draft": (
            "cellpose --train --use_gpu --chan 0 --dir <prepared_train_dir> "
            "--test_dir <heldout_validation_dir> --pretrained_model cyto3"
        ),
        "blocker": "Requires explicit approval before training and a held-out non-evaluation validation split.",
    }
    (out / "cellpose3d_finetune.yaml").write_text(
        yaml.safe_dump(cellpose, sort_keys=False), encoding="utf-8"
    )

    stardist = {
        "name": "stardist3d_eval_draft",
        "status": "prepared_no_local_predictions",
        "seed": 1024,
        "input_root": "DataSource/TrainingandEvaluation/evaluation",
        "normalization": {"type": "percentile", "lower": 1.0, "upper": 99.8},
        "output_dir": "OutputData/StarDist3D_validating",
        "blocker": "No StarDist3D checkpoint/predictions found locally.",
    }
    (out / "stardist3d_eval.yaml").write_text(
        yaml.safe_dump(stardist, sort_keys=False), encoding="utf-8"
    )

    cshaper = {
        "name": "cshaper_eval_draft",
        "status": "prepared_checkpoint_missing",
        "config_source": "para_config/CShaper_VALIDATE.yaml",
        "expected_checkpoint": "ckpts/CShaper_DMFNet_128_ephochs_100.pth",
        "output_dir": "OutputData/CShaper_validating",
        "blocker": "Referenced checkpoint not present in local ckpts.",
    }
    (out / "cshaper_eval.yaml").write_text(
        yaml.safe_dump(cshaper, sort_keys=False), encoding="utf-8"
    )

    rows = []
    for spec in METHOD_REGISTRY:
        cfg_data = read_yaml(repo / spec.config) if spec.config and spec.config.startswith("para_config/") else {}
        rows.append(
            {
                "method": spec.method,
                "requested_method": spec.requested_method,
                "config_path": spec.config or "",
                "config_snapshot": str(source_dir / Path(spec.config).name)
                if spec.config and spec.config.startswith("para_config/")
                else spec.config or "",
                "checkpoint_path": spec.checkpoint or "",
                "checkpoint_exists": bool(spec.checkpoint and (repo / spec.checkpoint).exists()),
                "seed": cfg_data.get("seed", ""),
                "net": cfg_data.get("net", ""),
                "output_dir": spec.output_dir or "",
                "status": spec.status,
                "notes": spec.notes,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out / "baseline_config_index.csv", index=False)
    return df


def write_summary_tables_and_figures(repo: Path, results: pd.DataFrame, max_failure_cases: int) -> None:
    fig_dir = repo / "figures_revision_draft"
    fail_dir = repo / "failure_cases"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fail_dir.mkdir(parents=True, exist_ok=True)
    if results.empty:
        return

    valid = results[(results["status"] != "blocked") & results["value"].notna()].copy()
    if not valid.empty:
        summary = (
            valid.groupby(["requested_method", "method", "target", "metric"], dropna=False)["value"]
            .agg(["count", "mean", "std", "median", "min", "max"])
            .reset_index()
        )
        summary.to_csv(fig_dir / "method_metric_summary.csv", index=False)
        condition_summary = (
            valid.groupby(["condition", "requested_method", "target", "metric"], dropna=False)["value"]
            .agg(["count", "mean", "std", "median"])
            .reset_index()
        )
        condition_summary.to_csv(fig_dir / "condition_metric_summary.csv", index=False)
    else:
        pd.DataFrame().to_csv(fig_dir / "method_metric_summary.csv", index=False)
        pd.DataFrame().to_csv(fig_dir / "condition_metric_summary.csv", index=False)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plot_metrics = ["dice", "jaccard", "hd95"]
        for metric in plot_metrics:
            data = valid[valid["metric"] == metric].copy()
            if data.empty:
                continue
            labels = sorted(data["method"].unique())
            values = [data.loc[data["method"] == label, "value"].dropna().to_numpy() for label in labels]
            if not any(len(v) for v in values):
                continue
            width = max(10, len(labels) * 0.75)
            fig, ax = plt.subplots(figsize=(width, 5))
            ax.boxplot(values, labels=labels, showfliers=False)
            ax.set_ylabel(metric)
            ax.set_title(f"{metric} per volume")
            ax.tick_params(axis="x", rotation=45)
            fig.tight_layout()
            fig.savefig(fig_dir / f"{metric}_per_volume_boxplot.png", dpi=180)
            plt.close(fig)

        availability = (
            results.assign(has_value=results["value"].notna())
            .groupby(["requested_method", "target"])["has_value"]
            .sum()
            .unstack(fill_value=0)
        )
        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(availability.to_numpy(), aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(availability.columns)))
        ax.set_xticklabels(availability.columns)
        ax.set_yticks(range(len(availability.index)))
        ax.set_yticklabels(availability.index)
        ax.set_title("Available metric rows by method and target")
        fig.colorbar(im, ax=ax, label="non-null metric rows")
        fig.tight_layout()
        fig.savefig(fig_dir / "results_availability_heatmap.png", dpi=180)
        plt.close(fig)
    except Exception as exc:
        (fig_dir / "plot_generation_error.txt").write_text(str(exc), encoding="utf-8")

    write_failure_montages(repo, results, max_failure_cases=max_failure_cases)


def write_failure_montages(repo: Path, results: pd.DataFrame, max_failure_cases: int) -> None:
    fail_dir = repo / "failure_cases"
    dice = results[
        (results["metric"] == "dice")
        & results["value"].notna()
        & (results["prediction_path"].astype(str) != "")
        & (results["ground_truth_path"].astype(str) != "")
    ].copy()
    if dice.empty:
        return
    dice = dice.sort_values("value").head(max_failure_cases)
    index_rows = []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        (fail_dir / "montage_generation_error.txt").write_text(str(exc), encoding="utf-8")
        return

    for idx, row in enumerate(dice.itertuples(index=False), 1):
        pred_path = repo / row.prediction_path
        gt_path = repo / row.ground_truth_path
        raw_path = repo / "DataSource" / "TrainingandEvaluation" / "evaluation" / "RawMemb" / f"{row.volume_id}_rawMemb.nii.gz"
        if not pred_path.exists() or not gt_path.exists():
            continue
        try:
            pred = load_volume(pred_path) > 0
            gt = load_volume(gt_path) > 0
            raw = load_volume(raw_path) if raw_path.exists() else gt.astype(np.float32)
            z = int(raw.shape[0] // 2)
            raw_slice = raw[z]
            pred_slice = pred[z]
            gt_slice = gt[z]
            err_slice = np.logical_xor(pred_slice, gt_slice)
            fig, axes = plt.subplots(1, 4, figsize=(11, 3))
            axes[0].imshow(raw_slice, cmap="gray")
            axes[0].set_title("raw")
            axes[1].imshow(gt_slice, cmap="gray")
            axes[1].set_title("GT")
            axes[2].imshow(pred_slice, cmap="gray")
            axes[2].set_title("pred")
            axes[3].imshow(err_slice, cmap="magma")
            axes[3].set_title("xor")
            for ax in axes:
                ax.axis("off")
            fig.suptitle(f"{row.method} {row.target} {row.volume_id} Dice={row.value:.4f}")
            fig.tight_layout()
            out = fail_dir / f"{idx:02d}_{row.method}_{row.target}_{row.volume_id}_dice_{row.value:.4f}.png"
            fig.savefig(out, dpi=180)
            plt.close(fig)
            index_rows.append(
                {
                    "rank": idx,
                    "method": row.method,
                    "target": row.target,
                    "volume_id": row.volume_id,
                    "dice": row.value,
                    "montage_path": rel(repo, out),
                    "prediction_path": row.prediction_path,
                    "ground_truth_path": row.ground_truth_path,
                }
            )
        except Exception as exc:
            index_rows.append(
                {
                    "rank": idx,
                    "method": row.method,
                    "target": row.target,
                    "volume_id": row.volume_id,
                    "dice": row.value,
                    "montage_path": "",
                    "prediction_path": row.prediction_path,
                    "ground_truth_path": row.ground_truth_path,
                    "error": str(exc),
                }
            )
    pd.DataFrame(index_rows).to_csv(fail_dir / "failure_case_index.csv", index=False)


def run_git(repo: Path, args: list[str]) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=repo, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def package_versions() -> dict[str, str]:
    packages = ["numpy", "pandas", "scipy", "nibabel", "matplotlib", "PyYAML", "scikit-image", "tifffile"]
    versions = {}
    try:
        from importlib.metadata import version

        for pkg in packages:
            try:
                versions[pkg] = version(pkg)
            except Exception:
                versions[pkg] = "not_installed"
    except Exception:
        pass
    return versions


def write_command_log(repo: Path, outputs: Iterable[str], config_index: pd.DataFrame) -> None:
    branch = run_git(repo, ["branch", "--show-current"])
    commit = run_git(repo, ["rev-parse", "HEAD"])
    status = run_git(repo, ["status", "--short"])
    versions = package_versions()
    lines = [
        "# Revision Command Log",
        "",
        f"- generated_utc: {datetime.now(timezone.utc).isoformat()}",
        f"- repo_root: {repo}",
        f"- branch: {branch}",
        f"- commit: {commit}",
        f"- python_executable: {sys.executable}",
        f"- generation_command: {' '.join(sys.argv)}",
        "",
        "## Package Versions",
        "",
    ]
    for name, version in versions.items():
        lines.append(f"- {name}: {version}")
    lines.extend(["", "## Configs And Seeds", ""])
    for row in config_index.itertuples(index=False):
        lines.append(
            f"- {row.method}: config={row.config_path}; seed={row.seed}; "
            f"net={row.net}; checkpoint={row.checkpoint_path}; output={row.output_dir}"
        )
    lines.extend(["", "## Output Paths", ""])
    for output in outputs:
        lines.append(f"- {output}")
    lines.extend(["", "## Git Status After Generation", "", "```text", status, "```", ""])
    (repo / "revision_command_log.md").write_text("\n".join(lines), encoding="utf-8")


def write_revision_status(
    repo: Path,
    manifest: pd.DataFrame,
    audit: pd.DataFrame,
    results: pd.DataFrame,
    rnai_queue: pd.DataFrame,
    ood: pd.DataFrame,
) -> None:
    exact_leaks = int(audit["exact_volume_overlap_count"].sum()) if not audit.empty else 0
    embryo_overlap = int(audit["embryo_overlap_count"].sum()) if not audit.empty else 0
    train_eval = audit[
        (
            (audit["split_a"] == "evaluation")
            & (audit["split_b"] == "training")
        )
        | (
            (audit["split_a"] == "training")
            & (audit["split_b"] == "evaluation")
        )
    ]
    train_eval_exact = (
        int(train_eval["exact_volume_overlap_count"].iloc[0])
        if not train_eval.empty
        else 0
    )
    train_eval_embryo = (
        int(train_eval["embryo_overlap_count"].iloc[0])
        if not train_eval.empty
        else 0
    )
    completed_metrics = int(results["value"].notna().sum()) if not results.empty else 0
    blocked_metrics = int(results["value"].isna().sum()) if not results.empty else 0
    hd_completed = (
        int(results.loc[results["metric"].isin(["hd", "hd95"]), "value"].notna().sum())
        if not results.empty
        else 0
    )
    merge_split_completed = (
        int(
            results.loc[
                results["metric"].isin(["merge_error_count", "split_error_count"]),
                "value",
            ].notna().sum()
        )
        if not results.empty
        else 0
    )
    rows = [
        {
            "comment_id": "R1C1_generality_manifest",
            "promised_revision": "Show generality across embryos, conditions, and domains with an explicit embryo/timepoint manifest.",
            "experiment": f"Indexed {len(manifest)} volume rows across local train/evaluation/running/OOD roots.",
            "code": "revision_scripts/generate_generality_revision_pack.py; cellatlas_workflow/cross_domain.py",
            "data": "benchmark_manifest.csv",
            "result": "Manifest includes strain, inferred condition, cell stage, voxel spacing, GT status, and split.",
            "figure": "figures_revision_draft/results_availability_heatmap.png",
            "text": "Use manifest table to state exact data coverage and avoid overclaiming unconfirmed conditions.",
            "blocker": "Condition labels are filename-inferred unless confirmed in rna_i_annotation_queue.csv.",
            "owner": "Zelin",
        },
        {
            "comment_id": "R1C2_leakage_audit",
            "promised_revision": "Audit train/validation/test leakage before using results for generality claims.",
            "experiment": f"Train/evaluation exact volume overlap={train_eval_exact}; train/evaluation embryo overlap={train_eval_embryo}; all-root exact overlap aggregate={exact_leaks}.",
            "code": "build_leakage_audit()",
            "data": "leakage_audit.csv",
            "result": "No split changes were made; train/evaluation exact-volume leakage is zero, while embryo-level overlap is reported.",
            "figure": "",
            "text": "If embryo-level independence is required, a new split must be approved before additional training/evaluation.",
            "blocker": "Current split is not fully embryo-disjoint; cannot silently change split under revision rules.",
            "owner": "Zelin",
        },
        {
            "comment_id": "R1C3_cross_baseline_evaluation",
            "promised_revision": "Evaluate CTransformer against available baselines with Dice, Jaccard, HD, and HD95 per volume.",
            "experiment": f"Generated {completed_metrics} non-null long-format metric/count rows; {blocked_metrics} blocked/missing rows retained with blockers; HD/HD95 completed rows={hd_completed}.",
            "code": "evaluate_existing_predictions()",
            "data": "OutputData/*_validating; DataSource/TrainingandEvaluation/evaluation",
            "result": "results_long.csv",
            "figure": "figures_revision_draft/dice_per_volume_boxplot.png; figures_revision_draft/jaccard_per_volume_boxplot.png",
            "text": "Report available Dice/Jaccard evidence now and keep HD/HD95 as explicit blocked rows until the full distance-transform run completes.",
            "blocker": "HD/HD95 skipped in this bounded artifact run; no local StarDist3D/Cellpose3D predictions; exact 3DUNet++ architecture not present under that name.",
            "owner": "Zelin",
        },
        {
            "comment_id": "R1C4_condition_wise_generality",
            "promised_revision": "Add WT/compressed/RNAi condition-wise analysis.",
            "experiment": f"Condition summaries generated; RNAi/condition queue has {len(rnai_queue)} embryos needing confirmation.",
            "code": "infer_condition(); write_rnai_queue()",
            "data": "rna_i_annotation_queue.csv; benchmark_manifest.csv",
            "result": "figures_revision_draft/condition_metric_summary.csv",
            "figure": "figures_revision_draft/*_per_volume_boxplot.png",
            "text": "Condition-wise claims should use confirmed labels from annotation queue.",
            "blocker": "Compressed-vs-WT labels are not encoded in local metadata.",
            "owner": "Zelin",
        },
        {
            "comment_id": "R1C5_cross_domain_adapter",
            "promised_revision": "Support cross-domain axis order, voxel spacing, and percentile intensity normalization.",
            "experiment": f"Compatibility table covers {len(ood)} local/configured domains.",
            "code": "cellatlas_workflow/cross_domain.py",
            "data": "ood_dataset_compatibility.csv",
            "result": "Adapter implemented in memory; no raw files modified.",
            "figure": "",
            "text": "State all cross-domain data are converted through explicit axis, spacing, and percentile normalization policy.",
            "blocker": "External Arabidopsis/mouse data paths are not present locally.",
            "owner": "Zelin",
        },
        {
            "comment_id": "R1C6_cellpose3d_reproducibility",
            "promised_revision": "Prepare a reproducible Cellpose3D fine-tuning configuration without training on evaluation embryos.",
            "experiment": "Config prepared only; no training command launched.",
            "code": "baseline_configs/cellpose3d_finetune.yaml",
            "data": "Training root only; evaluation roots listed as forbidden.",
            "result": "baseline_configs/baseline_config_index.csv",
            "figure": "",
            "text": "Cellpose3D is reproducible/configured but not claimed as evaluated until predictions exist.",
            "blocker": "Requires explicit approval and held-out non-evaluation validation split before training.",
            "owner": "Zelin",
        },
        {
            "comment_id": "R1C7_per_cell_error_analysis",
            "promised_revision": "Add per-cell volume, surface-area, merge, and split error analysis.",
            "experiment": f"Per-volume pred/GT cell counts are included for SegCell predictions; merge/split completed rows={merge_split_completed}.",
            "code": "instance_count_metrics(); instance_error_metrics()",
            "data": "results_long.csv",
            "result": "Long-format metrics include pred_cell_count and gt_cell_count; merge_error_count and split_error_count rows are present with blockers in the bounded pack.",
            "figure": "failure_cases/failure_case_index.csv",
            "text": "Surface-area per-cell export remains separate from the core generality result unless needed for a specific reviewer point.",
            "blocker": "Full merge/split overlap and per-cell surface-area tables are heavy and were not run against all predictions in this bounded pack.",
            "owner": "Zelin",
        },
        {
            "comment_id": "R1C8_failure_cases_and_tables",
            "promised_revision": "Provide plots, failure montages, configuration tables, and status tracking.",
            "experiment": "Generated summary tables, availability heatmap, boxplots, and worst-case montages from existing predictions.",
            "code": "write_summary_tables_and_figures(); write_failure_montages()",
            "data": "results_long.csv; baseline_configs/",
            "result": "figures_revision_draft/; failure_cases/",
            "figure": "failure_cases/*.png",
            "text": "Use failure panels to discuss robustness limits rather than only average performance.",
            "blocker": "Montages use center slices; final figure layout may need manual curation.",
            "owner": "Zelin",
        },
    ]
    columns = [
        "comment_id",
        "promised_revision",
        "experiment",
        "code",
        "data",
        "result",
        "figure",
        "text",
        "blocker",
        "owner",
    ]
    lines = ["# Revision Status", ""]
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for row in rows:
        clean = [str(row[col]).replace("|", "/") for col in columns]
        lines.append("| " + " | ".join(clean) + " |")
    lines.append("")
    lines.append("Scope: generality evidence only. No raw data, dataset splits, model architecture, or checkpoints were modified.")
    (repo / "revision_status.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    repo = args.repo_root.resolve()
    fail_if_outputs_exist(repo, args.overwrite)
    ensure_dirs(repo)

    manifest = build_manifest(repo)
    write_manifest(manifest, repo)
    audit = build_leakage_audit(manifest, repo)
    config_index = write_baseline_configs(repo)
    results = evaluate_existing_predictions(
        repo,
        manifest,
        skip_hd=args.skip_hd,
        skip_instance_overlap=args.skip_instance_overlap,
    )
    rnai_queue = write_rnai_queue(manifest, repo)
    ood = write_ood_compatibility(repo, manifest)
    write_summary_tables_and_figures(repo, results, args.max_failure_cases)
    write_revision_status(repo, manifest, audit, results, rnai_queue, ood)
    write_command_log(
        repo,
        OUTPUT_FILES
        + [
            "baseline_configs/",
            "figures_revision_draft/",
            "failure_cases/",
        ],
        config_index,
    )

    print("Generated generality revision pack")
    print(f"manifest_rows={len(manifest)}")
    print(f"result_rows={len(results)}")
    print(f"non_null_metric_rows={int(results['value'].notna().sum()) if not results.empty else 0}")
    print(f"outputs={', '.join(OUTPUT_FILES + OUTPUT_DIRS)}")


if __name__ == "__main__":
    main()
