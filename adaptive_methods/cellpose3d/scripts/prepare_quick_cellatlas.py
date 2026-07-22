#!/usr/bin/env python
"""Prepare a small CellAtlas subset for quick Cellpose3D fine-tuning."""

import argparse
import csv
import os
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage import measure


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-root",
        default="/home/cimda/Documents/disk1/zelinli_code/CellAtlas/DataSource/TrainingandEvaluation",
    )
    parser.add_argument(
        "--out-root",
        default="/home/cimda/Documents/disk1/zelinli_code/Cellpose3D/prepared_cellatlas_quick",
    )
    parser.add_argument("--train-count", type=int, default=4)
    parser.add_argument("--val-count", type=int, default=1)
    parser.add_argument("--raw-folder", default="RawMemb")
    parser.add_argument("--mask-folder", default="SegCell")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_nii(path, dtype=np.float32):
    data = np.asanyarray(nib.load(str(path)).dataobj)
    return data.astype(dtype, copy=False)


def normalize_image(image):
    lo, hi = np.percentile(image, [2, 98])
    denom = max(float(hi - lo), 1e-6)
    image = (image - lo) / denom
    return np.clip(image, 0.0, 1.0).astype(np.float32)


def raw_id(path, raw_folder):
    suffix = f"_raw{raw_folder[3:]}.nii.gz"
    name = path.name
    if name.endswith(suffix):
        return name[: -len(suffix)]
    return name.replace(".nii.gz", "")


def mask_path_for_id(split_root, mask_folder, sample_id):
    if mask_folder.startswith("Seg"):
        suffix = f"_seg{mask_folder[3:]}.nii.gz"
    else:
        suffix = ".nii.gz"
    return split_root / mask_folder / f"{sample_id}{suffix}"


def write_h5(path, groups):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        root = handle.create_group("data")
        for name, data in groups.items():
            root.create_dataset(name, data=data, chunks=True, compression="gzip")


def calculate_flows(instance_mask):
    flow_x = np.zeros(instance_mask.shape, dtype=np.float32)
    flow_y = np.zeros(instance_mask.shape, dtype=np.float32)
    flow_z = np.zeros(instance_mask.shape, dtype=np.float32)

    for props in measure.regionprops(instance_mask):
        coords = np.where(instance_mask == props.label)
        if coords[0].size == 0:
            continue
        center = props.centroid
        flow_x[coords] = np.tanh((coords[0] - center[0]) / 5.0)
        flow_y[coords] = np.tanh((coords[1] - center[1]) / 5.0)
        flow_z[coords] = np.tanh((coords[2] - center[2]) / 5.0)

    return flow_x, flow_y, flow_z


def convert_pair(raw_file, mask_file, out_root, split, raw_folder, overwrite=False):
    sample_id = raw_id(raw_file, raw_folder)
    image_h5 = out_root / split / "images" / f"{sample_id}_image.h5"
    mask_h5 = out_root / split / "masks" / f"{sample_id}_mask.h5"

    if image_h5.exists() and mask_h5.exists() and not overwrite:
        return image_h5, mask_h5

    image = normalize_image(load_nii(raw_file, np.float32))
    mask = load_nii(mask_file, np.int32)
    if image.shape != mask.shape:
        raise ValueError(f"Shape mismatch for {sample_id}: image {image.shape}, mask {mask.shape}")

    foreground = mask > 0
    distance = distance_transform_edt(foreground) - distance_transform_edt(~foreground)
    flow_x, flow_y, flow_z = calculate_flows(mask)

    write_h5(image_h5, {"image": image})
    write_h5(
        mask_h5,
        {
            "distance": distance.astype(np.float32),
            "flow_x": flow_x,
            "flow_y": flow_y,
            "flow_z": flow_z,
        },
    )
    return image_h5, mask_h5


def collect_pairs(source_root, split, raw_folder, mask_folder, limit):
    split_root = source_root / split
    raw_files = sorted((split_root / raw_folder).glob("*.nii.gz"))
    pairs = []
    for raw_file in raw_files:
        sample_id = raw_id(raw_file, raw_folder)
        mask_file = mask_path_for_id(split_root, mask_folder, sample_id)
        if mask_file.exists():
            pairs.append((raw_file, mask_file))
        if len(pairs) >= limit:
            break
    return pairs


def write_csv(csv_path, rows, data_root):
    with open(csv_path, "w", newline="") as handle:
        writer = csv.writer(handle, delimiter=";")
        for image_h5, mask_h5 in rows:
            writer.writerow([os.path.relpath(image_h5, data_root), os.path.relpath(mask_h5, data_root)])


def main():
    args = parse_args()
    source_root = Path(args.source_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    split_specs = [
        ("training", "train", args.train_count),
        ("evaluation", "val", args.val_count),
    ]
    for source_split, csv_prefix, limit in split_specs:
        rows = []
        pairs = collect_pairs(source_root, source_split, args.raw_folder, args.mask_folder, limit)
        if not pairs:
            raise RuntimeError(f"No pairs found for {source_split}/{args.raw_folder}+{args.mask_folder}")

        for idx, (raw_file, mask_file) in enumerate(pairs, start=1):
            print(f"[{csv_prefix}] converting {idx}/{len(pairs)}: {raw_file.name}")
            rows.append(
                convert_pair(raw_file, mask_file, out_root, csv_prefix, args.raw_folder, args.overwrite)
            )

        csv_path = out_root / f"cellatlas_quick_{csv_prefix}.csv"
        write_csv(csv_path, rows, out_root)
        print(f"Wrote {csv_path} with {len(rows)} pairs")

    print(f"Prepared data root: {out_root}")


if __name__ == "__main__":
    main()
