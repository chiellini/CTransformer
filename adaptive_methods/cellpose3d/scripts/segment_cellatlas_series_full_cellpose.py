#!/usr/bin/env python
"""Segment a full CellAtlas time series with Cellpose3D flow post-processing."""

import argparse
import csv
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

if "bool" not in np.__dict__:
    np.bool = np.bool_

from skimage.measure import label

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from models.UNet3D import UNet3D_module
import utils.postprocessing as cellpose_post


def _binary_closing_compat(image, selem=None, footprint=None, **kwargs):
    from skimage.morphology import binary_closing

    element = footprint if footprint is not None else selem
    try:
        return binary_closing(image, footprint=element, **kwargs)
    except TypeError:
        return binary_closing(image, selem=element, **kwargs)


cellpose_post.binary_closing = _binary_closing_compat
cellpose_flowcontrol = cellpose_post.cellpose_flowcontrol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-dir",
        default="/home/cimda/Documents/disk1/zelinli_code/CellAtlas/DataSource/RunningDataset/200113plc1p2/RawMemb",
    )
    parser.add_argument("--pattern", default="*_rawMemb.nii.gz")
    parser.add_argument(
        "--checkpoint",
        default="/home/cimda/Documents/disk1/zelinli_code/Cellpose3D/results/cellatlas_quick_finetuned.pt",
    )
    parser.add_argument(
        "--out-dir",
        default="/home/cimda/Documents/disk1/zelinli_code/Cellpose3D/results/200113plc1p2_full_cellpose",
    )
    parser.add_argument("--patch-size", type=int, nargs=3, default=(64, 128, 128))
    parser.add_argument("--stride", type=int, nargs=3, default=(48, 96, 96))
    parser.add_argument("--fg-thresh", type=float, default=0.5)
    parser.add_argument("--flow-thresh", type=float, default=0.8)
    parser.add_argument("--fg-overlap-thresh", type=float, default=0.5)
    parser.add_argument("--convexity-thresh", type=float, default=0.1)
    parser.add_argument("--min-diam", type=int, default=5)
    parser.add_argument("--max-diam", type=int, default=100)
    parser.add_argument("--niter", type=int, default=100)
    parser.add_argument("--smoothing-var", type=int, default=1)
    parser.add_argument("--step-size", type=int, default=1)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--timepoint-min", type=int, default=None)
    parser.add_argument("--timepoint-max", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--no-cache-maps", action="store_true")
    return parser.parse_args()


def sample_id_from_raw(path):
    return path.name.replace("_rawMemb.nii.gz", "")


def load_nii(path):
    image = nib.load(str(path))
    return np.asanyarray(image.dataobj), image


def save_nii(path, data, reference_img, dtype=np.uint16):
    path.parent.mkdir(parents=True, exist_ok=True)
    output = nib.Nifti1Image(data.astype(dtype), reference_img.affine, reference_img.header)
    nib.save(output, str(path))


def normalize_image(image):
    image = image.astype(np.float32, copy=False)
    lo, hi = np.percentile(image, [2, 98])
    return np.clip((image - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0).astype(np.float32)


def starts_for_dim(size, patch, stride):
    if size <= patch:
        return [0]
    starts = list(range(0, size - patch + 1, stride))
    if starts[-1] != size - patch:
        starts.append(size - patch)
    return starts


def load_model(checkpoint_path, patch_size, device):
    model = UNet3D_module(
        patch_size=tuple(patch_size),
        in_channels=1,
        out_channels=4,
        feat_channels=16,
        out_activation="tanh",
        norm_method="instance",
    )
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    if any(k.startswith("network.") for k in state_dict):
        state_dict = {k.replace("network.", "", 1): v for k, v in state_dict.items() if k.startswith("network.")}
    else:
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_maps(model, image, patch_size, stride, device):
    patch_size = tuple(patch_size)
    stride = tuple(stride)
    starts = [starts_for_dim(s, p, st) for s, p, st in zip(image.shape, patch_size, stride)]
    prediction = np.zeros((4,) + image.shape, dtype=np.float32)
    norm = np.zeros(image.shape, dtype=np.float32)
    total = len(starts[0]) * len(starts[1]) * len(starts[2])
    done = 0
    for x in starts[0]:
        for y in starts[1]:
            for z in starts[2]:
                patch = image[x : x + patch_size[0], y : y + patch_size[1], z : z + patch_size[2]]
                tensor = torch.from_numpy(patch[None, None]).to(device)
                pred = model(tensor.float()).detach().cpu().numpy()[0]
                prediction[:, x : x + patch_size[0], y : y + patch_size[1], z : z + patch_size[2]] += pred
                norm[x : x + patch_size[0], y : y + patch_size[1], z : z + patch_size[2]] += 1.0
                done += 1
                if done % 10 == 0 or done == total:
                    print(f"    patches {done}/{total}", flush=True)
    prediction /= np.maximum(norm[None], 1e-6)
    return np.clip(prediction, -1.0, 1.0).astype(np.float32)


def append_manifest(path, row):
    write_header = not path.exists()
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main():
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    seg_dir = out_dir / "SegCell"
    flow_dir = out_dir / "flows"
    seg_dir.mkdir(parents=True, exist_ok=True)
    flow_dir.mkdir(parents=True, exist_ok=True)

    raw_files = sorted(raw_dir.glob(args.pattern))
    if args.timepoint_min is not None or args.timepoint_max is not None:
        filtered = []
        for raw_file in raw_files:
            sid = sample_id_from_raw(raw_file)
            parts = sid.split("_")
            if len(parts) < 2 or not parts[1].isdigit():
                continue
            timepoint = int(parts[1])
            if args.timepoint_min is not None and timepoint < int(args.timepoint_min):
                continue
            if args.timepoint_max is not None and timepoint > int(args.timepoint_max):
                continue
            filtered.append(raw_file)
        raw_files = filtered
    raw_files = raw_files[args.start_index :]
    if args.limit > 0:
        raw_files = raw_files[: args.limit]

    manifest = out_dir / "segmentation_manifest.csv"
    model = load_model(args.checkpoint, args.patch_size, torch.device(args.device))

    print(f"Found {len(raw_files)} files to process", flush=True)
    for index, raw_file in enumerate(raw_files, start=1):
        sid = sample_id_from_raw(raw_file)
        pred_file = seg_dir / f"{sid}_segCell_cellpose3d.nii.gz"
        flow_file = flow_dir / f"{sid}_pred_maps.npz"
        print(f"[{index}/{len(raw_files)}] {sid}", flush=True)

        if pred_file.exists() and args.skip_existing:
            pred, _ = load_nii(pred_file)
            pred_instances = int(len(np.unique(pred)) - 1)
            print(f"    skipping existing output, pred_instances={pred_instances}", flush=True)
            append_manifest(
                manifest,
                {
                    "sample_id": sid,
                    "raw_file": str(raw_file),
                    "seg_file": str(pred_file),
                    "pred_instances": pred_instances,
                    "status": "skipped_existing",
                },
            )
            continue

        raw, raw_img = load_nii(raw_file)
        if flow_file.exists():
            print("    loading cached 4-channel prediction maps", flush=True)
            pred_maps = np.load(flow_file)["pred_maps"]
        else:
            pred_maps = predict_maps(model, normalize_image(raw), args.patch_size, args.stride, torch.device(args.device))
            if not args.no_cache_maps:
                np.savez_compressed(flow_file, pred_maps=pred_maps)

        print("    running Cellpose3D flow post-processing", flush=True)
        pred = cellpose_flowcontrol(
            pred_maps[0],
            pred_maps[1],
            pred_maps[2],
            pred_maps[3],
            niter=args.niter,
            njobs=1,
            min_diameter=args.min_diam,
            max_diameter=args.max_diam,
            step_size=args.step_size,
            smoothing_var=args.smoothing_var,
            fg_thresh=args.fg_thresh,
            fg_overlap_thresh=args.fg_overlap_thresh,
            flow_thresh=args.flow_thresh,
            convexity_thresh=args.convexity_thresh,
            normalize_flows=True,
            invert_flows=False,
            verbose=False,
        )
        pred = label(pred).astype(np.int32, copy=False)
        save_nii(pred_file, pred, raw_img)
        pred_instances = int(len(np.unique(pred)) - 1)
        print(f"    saved {pred_file}, pred_instances={pred_instances}", flush=True)
        append_manifest(
            manifest,
            {
                "sample_id": sid,
                "raw_file": str(raw_file),
                "seg_file": str(pred_file),
                "pred_instances": pred_instances,
                "status": "done",
            },
        )


if __name__ == "__main__":
    main()
