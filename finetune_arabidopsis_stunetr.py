#!/usr/bin/env python
"""One-volume fine-tuning for sTUNETr on Arabidopsis cell-wall labels."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from networks import SwinUNETR


REPO_ROOT = Path(__file__).resolve().parent
RAW_DIR = (
    REPO_ROOT
    / "DataSource/Other Oganism Datasets/Arabidopsis_RunDataset/ArabidopsisEmb/RawMemb"
)
GT_DIR = (
    REPO_ROOT
    / "DataSource/Other Oganism Datasets/Arabidopsis_RunDataset_Output/ArabidopsisEmb/SegCell"
)
DEFAULT_PRETRAINED = (
    REPO_ROOT / "ckpts/sTUNETr_1_20240203/model_epoch_1000_edt6_sTUNETr.pth"
)


def _load(path: Path, dtype: np.dtype) -> np.ndarray:
    return np.asanyarray(nib.load(str(path)).dataobj).astype(dtype, copy=False)


def _normalize(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32, copy=False)
    lo, hi = np.percentile(image, [2, 98])
    scale = max(float(hi - lo), 1.0e-6)
    return np.clip((image - lo) / scale, 0.0, 1.0).astype(np.float32, copy=False)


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


def _edt_target(boundary: np.ndarray, threshold: int) -> np.ndarray:
    distance = ndimage.distance_transform_edt(~boundary)
    np.minimum(distance, threshold, out=distance)
    return ((threshold - distance) / float(threshold)).astype(np.float32, copy=False)


def _crop_start(
    shape: tuple[int, int, int],
    roi: tuple[int, int, int],
    center: tuple[int, int, int],
    rng: np.random.Generator,
) -> tuple[int, int, int]:
    starts = []
    for size, width, coordinate in zip(shape, roi, center):
        if size <= width:
            starts.append(0)
            continue
        proposed = int(coordinate) - int(rng.integers(0, width))
        starts.append(max(0, min(size - width, proposed)))
    return tuple(starts)


def _extract(volume: np.ndarray, start: tuple[int, int, int], roi: tuple[int, int, int]) -> np.ndarray:
    slices = tuple(slice(offset, offset + width) for offset, width in zip(start, roi))
    patch = volume[slices]
    padding = [(0, max(0, width - size)) for width, size in zip(roi, patch.shape)]
    if any(right > 0 for _, right in padding):
        patch = np.pad(patch, padding, mode="reflect")
    return patch


def _strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }


def _load_checkpoint(model: torch.nn.Module, path: Path) -> None:
    checkpoint = torch.load(str(path), map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(_strip_module_prefix(state_dict), strict=True)


def _freeze_encoder(model: SwinUNETR) -> None:
    frozen_prefixes = ("swinViT", "encoder1", "encoder2", "encoder3", "encoder4", "encoder10")
    for name, parameter in model.named_parameters():
        if name.startswith(frozen_prefixes):
            parameter.requires_grad = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune sTUNETr on one Arabidopsis volume.")
    parser.add_argument("--train-id", required=True, choices=("001", "002", "003", "004"))
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--gt-dir", type=Path, default=GT_DIR)
    parser.add_argument("--pretrained", type=Path, default=DEFAULT_PRETRAINED)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--roi-size", type=int, nargs=3, default=(128, 128, 128))
    parser.add_argument("--lr", type=float, default=1.0e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0e-6)
    parser.add_argument("--edt-threshold", type=int, default=6)
    parser.add_argument("--wall-crop-probability", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--train-all", action="store_true", help="Fine-tune encoder and decoder.")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    sample_id = f"ArabidopsisEmb_{args.train_id}"
    raw_path = args.raw_dir / f"{sample_id}_rawMemb.nii.gz"
    gt_path = args.gt_dir / f"{sample_id}_segCell.nii.gz"
    if not raw_path.exists() or not gt_path.exists():
        raise FileNotFoundError(f"Missing training pair: {raw_path} / {gt_path}")

    raw = _normalize(_load(raw_path, np.float32))
    labels = _load(gt_path, np.int32)
    if raw.shape != labels.shape:
        raise ValueError(f"Shape mismatch: raw={raw.shape}, labels={labels.shape}")
    boundary = _label_boundary(labels, dilation=1)
    target = _edt_target(boundary, args.edt_threshold)
    wall_indices = np.flatnonzero(boundary)
    if wall_indices.size == 0:
        raise ValueError(f"No cell walls found in {gt_path}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = SwinUNETR(
        img_size=tuple(args.roi_size),
        in_channels=2,
        out_channels=2,
        feature_size=48,
        use_checkpoint=bool(args.train_all),
    )
    _load_checkpoint(model, args.pretrained)
    if not args.train_all:
        _freeze_encoder(model)
    model.to(device)
    model.train()

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    amp_enabled = device.type == "cuda" and not args.no_amp
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    rng = np.random.default_rng(args.seed)
    roi = tuple(int(value) for value in args.roi_size)

    print(f"Training sample: {sample_id}, shape={raw.shape}, wall_voxels={wall_indices.size}")
    print(
        f"Device: {device}; steps={args.steps}; roi={roi}; "
        f"trainable={sum(p.numel() for p in trainable):,}; amp={amp_enabled}"
    )

    last_loss = float("nan")
    for step in range(1, args.steps + 1):
        if rng.random() < args.wall_crop_probability:
            flat_index = int(wall_indices[int(rng.integers(0, wall_indices.size))])
            center = tuple(int(value) for value in np.unravel_index(flat_index, raw.shape))
        else:
            center = tuple(int(rng.integers(0, size)) for size in raw.shape)
        start = _crop_start(raw.shape, roi, center, rng)
        raw_patch = _extract(raw, start, roi)
        target_patch = _extract(target, start, roi)

        for axis in range(3):
            if rng.random() < 0.5:
                raw_patch = np.flip(raw_patch, axis=axis)
                target_patch = np.flip(target_patch, axis=axis)
        raw_patch = np.clip(
            raw_patch * float(rng.uniform(0.9, 1.1)) + float(rng.uniform(-0.05, 0.05)),
            0.0,
            1.0,
        )

        raw_tensor = torch.from_numpy(np.ascontiguousarray(raw_patch))[None, None].float().to(device)
        raw_tensor = raw_tensor.repeat(1, 2, 1, 1, 1)
        target_tensor = torch.from_numpy(np.ascontiguousarray(target_patch))[None, None].float().to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            prediction = model(raw_tensor)[:, :1]
            voxel_loss = F.mse_loss(
                torch.log1p(prediction.clamp(min=0.0)),
                torch.log1p(target_tensor),
                reduction="none",
            )
            weight = 1.0 + 4.0 * (target_tensor > 0).float()
            loss = (voxel_loss * weight).mean()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        last_loss = float(loss.detach().cpu())
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(f"step {step:04d}/{args.steps}: loss={last_loss:.7f}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "train_id": args.train_id,
            "steps": args.steps,
            "train_loss": last_loss,
            "roi_size": roi,
            "edt_threshold": args.edt_threshold,
            "pretrained": str(args.pretrained),
            "encoder_frozen": not args.train_all,
        },
        str(args.output),
    )
    print(f"Saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
