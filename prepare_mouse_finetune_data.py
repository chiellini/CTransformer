#!/usr/bin/env python
"""Prepare mouse mTmG data for quick Cellpose3D and DMFNet_1ch fine-tuning."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
from scipy import ndimage
from skimage import measure


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_RAW_ROOT = REPO_ROOT / "DataSource/Other Oganism Datasets/Mouse_mTmG_RunDataset/mTmGEmb/RawMemb"
DEFAULT_SEGCELL_ROOT = REPO_ROOT / "DataSource/Other Oganism Datasets/Mouse_mTmG_RunDataset_Output/mTmGEmb/SegCell"
DEFAULT_OUT_ROOT = REPO_ROOT / "DataSource/Other Oganism Datasets/Mouse_mTmG_FinetuneData_split10"


def _parse_tps(value: str) -> list[int]:
    out = []
    for item in str(value).split(","):
        item = item.strip()
        if item:
            out.append(int(item))
    return out


def _link_or_copy(src: Path, dst: Path, overwrite: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if not overwrite:
            return
        dst.unlink()
    try:
        dst.symlink_to(src)
    except OSError:
        data, img = _load(src)
        _save(dst, data, img, data.dtype)


def _tp_label(tp: int) -> str:
    return f"{int(tp):03d}"


def _load(path: Path) -> tuple[np.ndarray, nib.Nifti1Image]:
    img = nib.load(str(path))
    return np.asanyarray(img.dataobj), img


def _save(path: Path, data: np.ndarray, ref_img: nib.Nifti1Image, dtype) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = nib.Nifti1Image(data.astype(dtype, copy=False), ref_img.affine, ref_img.header)
    nib.save(out, str(path))


def _normalize_to_255(raw: np.ndarray) -> np.ndarray:
    raw = raw.astype(np.float32, copy=False)
    lo, hi = np.percentile(raw, [2.0, 98.0])
    scaled = (raw - lo) / max(float(hi - lo), 1e-6)
    return np.clip(scaled, 0.0, 1.0) * 255.0


def _boundary_from_labels(labels: np.ndarray, dilation: int = 1) -> np.ndarray:
    labels = np.asarray(labels)
    boundary = np.zeros(labels.shape, dtype=bool)
    for axis in range(labels.ndim):
        diff = np.diff(labels, axis=axis) != 0
        before = [slice(None)] * labels.ndim
        after = [slice(None)] * labels.ndim
        before[axis] = slice(0, -1)
        after[axis] = slice(1, None)
        boundary[tuple(before)] |= diff
        boundary[tuple(after)] |= diff
    if dilation > 0:
        boundary = ndimage.binary_dilation(boundary, iterations=int(dilation))
    return boundary.astype(np.uint8)


def _calculate_flows(instance_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    flow_x = np.zeros(instance_mask.shape, dtype=np.float32)
    flow_y = np.zeros(instance_mask.shape, dtype=np.float32)
    flow_z = np.zeros(instance_mask.shape, dtype=np.float32)
    for props in measure.regionprops(instance_mask.astype(np.int32, copy=False)):
        coords = props.coords
        if coords.size == 0:
            continue
        index = tuple(coords.T)
        center = props.centroid
        flow_x[index] = np.tanh((coords[:, 0] - center[0]) / 5.0)
        flow_y[index] = np.tanh((coords[:, 1] - center[1]) / 5.0)
        flow_z[index] = np.tanh((coords[:, 2] - center[2]) / 5.0)
    return flow_x, flow_y, flow_z


def _write_h5(path: Path, groups: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        root = handle.create_group("data")
        for name, data in groups.items():
            root.create_dataset(name, data=data, chunks=True, compression="gzip")


def _write_cellpose_pair(out_root: Path, split: str, sample_id: str,
                         raw_norm_255: np.ndarray, labels: np.ndarray,
                         overwrite: bool) -> tuple[Path, Path]:
    image_path = out_root / "cellpose3d" / split / "images" / f"{sample_id}_image.h5"
    mask_path = out_root / "cellpose3d" / split / "masks" / f"{sample_id}_mask.h5"
    if image_path.exists() and mask_path.exists() and not overwrite:
        return image_path, mask_path

    image = (raw_norm_255 / 255.0).astype(np.float32, copy=False)
    foreground = labels > 0
    distance = ndimage.distance_transform_edt(foreground) - ndimage.distance_transform_edt(~foreground)
    flow_x, flow_y, flow_z = _calculate_flows(labels)
    _write_h5(image_path, {"image": image})
    _write_h5(mask_path, {
        "distance": distance.astype(np.float32, copy=False),
        "flow_x": flow_x,
        "flow_y": flow_y,
        "flow_z": flow_z,
    })
    return image_path, mask_path


def _write_csv(csv_path: Path, rows: list[tuple[Path, Path]], data_root: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as handle:
        writer = csv.writer(handle, delimiter=";")
        for image_path, mask_path in rows:
            writer.writerow([os.path.relpath(image_path, data_root), os.path.relpath(mask_path, data_root)])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare mouse mTmG fine-tune data.")
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--segcell-root", type=Path, default=DEFAULT_SEGCELL_ROOT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--train-tps", default="1,11,21,31,41,51,61,71,81,91,101,111")
    parser.add_argument("--val-tps", default="")
    parser.add_argument("--embryo-name", default="mTmGEmb")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    train_tps = set(_parse_tps(args.train_tps))
    val_tps = set(_parse_tps(args.val_tps))
    all_needed_tps = sorted(train_tps | val_tps)

    dmf_train_root = args.out_root / "dmfnet_1ch" / "training"
    run_root = args.out_root / "run_dataset_normalized_all"
    holdout_run_root = args.out_root / "run_dataset_holdout_normalized"
    cellpose_root = args.out_root / "cellpose3d"
    rows = {"train": [], "val": []}

    raw_files = sorted(args.raw_root.glob(f"{args.embryo_name}_*_rawMemb.nii.gz"))
    all_tps = [
        int(raw_file.name.split("_")[1])
        for raw_file in raw_files
    ]
    holdout_tps = sorted(tp for tp in all_tps if tp not in train_tps)
    split_rows = []

    print(f"Normalizing {len(raw_files)} raw timepoints into {run_root}")
    for raw_file in raw_files:
        tp = int(raw_file.name.split("_")[1])
        tp_s = _tp_label(tp)
        sample_id = f"{args.embryo_name}_{tp_s}"
        raw, raw_img = _load(raw_file)
        raw_norm = _normalize_to_255(raw)
        run_raw = run_root / args.embryo_name / "RawMemb" / f"{sample_id}_rawMemb.nii.gz"
        run_nuc = run_root / args.embryo_name / "RawNuc" / f"{sample_id}_rawNuc.nii.gz"
        if args.overwrite or not run_raw.exists():
            _save(run_raw, raw_norm, raw_img, np.float32)
        if args.overwrite or not run_nuc.exists():
            _save(run_nuc, raw_norm, raw_img, np.float32)

        split = "train" if tp in train_tps else "holdout"
        split_rows.append({
            "embryo": args.embryo_name,
            "timepoint": tp_s,
            "split": split,
            "raw_path": str(raw_file),
        })
        if tp in holdout_tps:
            holdout_raw = holdout_run_root / args.embryo_name / "RawMemb" / f"{sample_id}_rawMemb.nii.gz"
            holdout_nuc = holdout_run_root / args.embryo_name / "RawNuc" / f"{sample_id}_rawNuc.nii.gz"
            _link_or_copy(run_raw, holdout_raw, overwrite=args.overwrite)
            _link_or_copy(run_nuc, holdout_nuc, overwrite=args.overwrite)

        if tp not in all_needed_tps:
            continue

        segcell_path = args.segcell_root / f"{sample_id}_segCell.nii.gz"
        labels, label_img = _load(segcell_path)
        labels = labels.astype(np.int32, copy=False)
        boundary = _boundary_from_labels(labels, dilation=1)

        dmf_raw = dmf_train_root / "RawMemb" / f"{sample_id}_rawMemb.nii.gz"
        dmf_seg = dmf_train_root / "SegMemb" / f"{sample_id}_segMemb.nii.gz"
        if args.overwrite or not dmf_raw.exists():
            _save(dmf_raw, raw_norm, raw_img, np.float32)
        if args.overwrite or not dmf_seg.exists():
            _save(dmf_seg, boundary, label_img, np.uint8)

        if tp in train_tps:
            rows["train"].append(_write_cellpose_pair(
                args.out_root,
                "train",
                sample_id,
                raw_norm,
                labels,
                overwrite=args.overwrite,
            ))
        elif tp in val_tps:
            rows["val"].append(_write_cellpose_pair(
                args.out_root,
                "val",
                sample_id,
                raw_norm,
                labels,
                overwrite=args.overwrite,
            ))

    _write_csv(cellpose_root / "mouse_mTmG_train.csv", rows["train"], cellpose_root)
    _write_csv(cellpose_root / "mouse_mTmG_val.csv", rows["val"], cellpose_root)
    split_manifest = args.out_root / "mouse_mTmG_split10_manifest.csv"
    split_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(split_manifest, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["embryo", "timepoint", "split", "raw_path"])
        writer.writeheader()
        writer.writerows(split_rows)
    print(f"DMFNet training root: {dmf_train_root}")
    print(f"Normalized run root: {run_root}")
    print(f"Holdout run root: {holdout_run_root}")
    print(f"Cellpose3D root: {cellpose_root}")
    print(f"Split manifest: {split_manifest}")
    print(f"Prepared {len(rows['train'])} train and {len(rows['val'])} val Cellpose3D pairs")
    print(f"Train timepoints: {len(train_tps)}; holdout timepoints: {len(holdout_tps)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
