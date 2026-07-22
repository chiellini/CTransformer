#!/usr/bin/env python
"""Full Cellpose3D flow post-processing on CellAtlas evaluation data."""

import argparse
import csv
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from skimage.measure import label

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from models.UNet3D import UNet3D_module
import utils.postprocessing as cellpose_post


def _binary_closing_compat(image, selem=None, footprint=None, **kwargs):
    from skimage.morphology import binary_closing

    return binary_closing(image, footprint=footprint if footprint is not None else selem, **kwargs)


cellpose_post.binary_closing = _binary_closing_compat
cellpose_flowcontrol = cellpose_post.cellpose_flowcontrol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--eval-root",
        default="/home/cimda/Documents/disk1/zelinli_code/CellAtlas/DataSource/TrainingandEvaluation/evaluation",
    )
    parser.add_argument(
        "--checkpoint",
        default="/home/cimda/Documents/disk1/zelinli_code/Cellpose3D/results/cellatlas_quick_finetuned.pt",
    )
    parser.add_argument(
        "--out-dir",
        default="/home/cimda/Documents/disk1/zelinli_code/Cellpose3D/results/cellatlas_eval_full_cellpose",
    )
    parser.add_argument(
        "--cache-dir",
        default="/home/cimda/Documents/disk1/zelinli_code/Cellpose3D/results/cellatlas_eval_inference/flows",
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
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-existing", action="store_true")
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
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = checkpoint.get("state_dict", checkpoint)
    state_dict = {k.replace("network.", "", 1): v for k, v in state_dict.items() if k.startswith("network.")}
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


def binary_metrics(pred, gt):
    pred_bin = pred > 0
    gt_bin = gt > 0
    inter = int(np.logical_and(pred_bin, gt_bin).sum())
    pred_sum = int(pred_bin.sum())
    gt_sum = int(gt_bin.sum())
    union = int(np.logical_or(pred_bin, gt_bin).sum())
    dice = 1.0 if pred_sum + gt_sum == 0 else 2.0 * inter / float(pred_sum + gt_sum)
    iou = 1.0 if union == 0 else inter / float(union)
    return dice, iou, pred_sum, gt_sum


def remap_and_instance_metrics(pred, gt):
    pred = pred.astype(np.int64, copy=False)
    gt = gt.astype(np.int64, copy=False)
    pred_ids, pred_inv, pred_counts = np.unique(pred, return_inverse=True, return_counts=True)
    gt_ids, gt_inv, gt_counts = np.unique(gt, return_inverse=True, return_counts=True)
    pred_fg_idx = np.flatnonzero(pred_ids != 0)
    gt_fg_idx = np.flatnonzero(gt_ids != 0)
    if len(gt_fg_idx) == 0:
        return 1.0, 1.0, 0, pred.astype(np.int32)
    if len(pred_fg_idx) == 0:
        return 0.0, 0.0, len(gt_fg_idx), np.zeros_like(pred, dtype=np.int32)

    flat = (gt_inv.astype(np.int64) * len(pred_ids) + pred_inv.astype(np.int64)).ravel()
    overlap = np.bincount(flat, minlength=len(gt_ids) * len(pred_ids)).reshape(len(gt_ids), len(pred_ids))
    inter = overlap[np.ix_(gt_fg_idx, pred_fg_idx)].astype(np.float64)
    gt_size = gt_counts[gt_fg_idx].astype(np.float64)[:, None]
    pred_size = pred_counts[pred_fg_idx].astype(np.float64)[None, :]
    iou_matrix = inter / np.maximum(gt_size + pred_size - inter, 1.0e-6)

    gt_match, pred_match = linear_sum_assignment(-iou_matrix)
    lut = np.zeros(int(pred_ids.max()) + 1, dtype=np.int32)
    assigned_pred = set()
    for local_gt, local_pred in zip(gt_match, pred_match):
        pred_value = int(pred_ids[pred_fg_idx[local_pred]])
        gt_value = int(gt_ids[gt_fg_idx[local_gt]])
        if iou_matrix[local_gt, local_pred] > 0:
            lut[pred_value] = gt_value
            assigned_pred.add(pred_value)
    next_label = int(gt_ids.max())
    for pred_value in pred_ids[pred_fg_idx]:
        pred_value = int(pred_value)
        if pred_value not in assigned_pred:
            next_label += 1
            lut[pred_value] = next_label
    remapped = lut[pred]

    dices = []
    ious = []
    for gt_idx in gt_fg_idx:
        gt_value = int(gt_ids[gt_idx])
        gt_mask = gt == gt_value
        pred_mask = remapped == gt_value
        hit = int(np.logical_and(gt_mask, pred_mask).sum())
        denom = int(gt_mask.sum() + pred_mask.sum())
        union = int(np.logical_or(gt_mask, pred_mask).sum())
        dices.append(0.0 if denom == 0 else 2.0 * hit / float(denom))
        ious.append(0.0 if union == 0 else hit / float(union))
    return float(np.mean(dices)), float(np.mean(ious)), len(gt_fg_idx), remapped


def main():
    args = parse_args()
    eval_root = Path(args.eval_root)
    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)
    pred_dir = out_dir / "SegCell"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    raw_files = sorted((eval_root / "RawMemb").glob("*_rawMemb.nii.gz"))
    if args.limit > 0:
        raw_files = raw_files[: args.limit]

    model = load_model(args.checkpoint, args.patch_size, torch.device(args.device))
    rows = []
    for index, raw_file in enumerate(raw_files, start=1):
        sid = sample_id_from_raw(raw_file)
        gt_file = eval_root / "SegCell" / f"{sid}_segCell.nii.gz"
        pred_file = pred_dir / f"{sid}_segCell_pred.nii.gz"
        remap_file = pred_dir / f"{sid}_segCell_pred_remap.nii.gz"
        flow_file = cache_dir / f"{sid}_pred_maps.npz"
        print(f"[{index}/{len(raw_files)}] {sid}", flush=True)

        raw, raw_img = load_nii(raw_file)
        gt, _ = load_nii(gt_file)
        gt = gt.astype(np.int32, copy=False)

        if pred_file.exists() and remap_file.exists() and args.skip_existing:
            print("    loading existing full Cellpose3D output", flush=True)
            pred, _ = load_nii(pred_file)
            pred = pred.astype(np.int32, copy=False)
        else:
            if flow_file.exists():
                print("    loading cached 4-channel prediction maps", flush=True)
                pred_maps = np.load(flow_file)["pred_maps"]
            else:
                pred_maps = predict_maps(model, normalize_image(raw), args.patch_size, args.stride, torch.device(args.device))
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

        inst_dice, inst_iou, gt_instances, remapped = remap_and_instance_metrics(pred, gt)
        save_nii(remap_file, remapped, raw_img)
        bin_dice, bin_iou, pred_voxels, gt_voxels = binary_metrics(pred, gt)
        row = {
            "sample_id": sid,
            "dice_instance_cellatlas": inst_dice,
            "iou_instance_cellatlas": inst_iou,
            "dice_binary": bin_dice,
            "iou_binary": bin_iou,
            "gt_instances": gt_instances,
            "pred_instances": int(len(np.unique(pred)) - 1),
            "pred_voxels": pred_voxels,
            "gt_voxels": gt_voxels,
        }
        rows.append(row)
        print(
            f"    pred_instances={row['pred_instances']} "
            f"instance dice={inst_dice:.6f} iou={inst_iou:.6f}; "
            f"binary dice={bin_dice:.6f} iou={bin_iou:.6f}",
            flush=True,
        )

    metrics_path = out_dir / "cellatlas_eval_full_metrics.csv"
    with open(metrics_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    weights = np.array([row["gt_instances"] for row in rows], dtype=np.float64)
    summary = {"n_samples": len(rows)}
    for key in ["dice_instance_cellatlas", "iou_instance_cellatlas", "dice_binary", "iou_binary"]:
        values = np.array([row[key] for row in rows], dtype=np.float64)
        summary[f"{key}_weighted"] = float(np.average(values, weights=weights))
        summary[f"{key}_mean"] = float(np.mean(values))
    summary_path = out_dir / "cellatlas_eval_full_summary.csv"
    with open(summary_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
    print(f"Wrote {metrics_path}")
    print(f"Wrote {summary_path}")
    print(summary)


if __name__ == "__main__":
    main()
