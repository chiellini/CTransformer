#!/usr/bin/env python3
"""Fine-tune SwinUNETR_4D_Input on early RNAi SegCell ground truth."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from skimage.transform import resize

from networks import SwinUNETR


ROOT = Path(__file__).resolve().parent
EMBRYO = "200122plc1lag1ip1"
AVAILABLE_TIMEPOINTS = (82, 116, 124, 153, 173)
TRAINABLE_PREFIX = AVAILABLE_TIMEPOINTS
RAW_DIR = ROOT / "DataSource/RunningDataset" / EMBRYO / "RawMemb"
GT_DIR = ROOT / "DataSource/TrainingandEvaluation/evaluationRNAiembryos"
DEFAULT_PRETRAINED = ROOT / "ckpts/SwinUNETR_4D_Input/model_last.pth"


def load_volume(path: Path, dtype: np.dtype) -> np.ndarray:
    return np.asanyarray(nib.load(str(path)).dataobj).astype(dtype, copy=False)


def boundary_from_labels(labels: np.ndarray) -> np.ndarray:
    boundary = np.zeros(labels.shape, dtype=bool)
    for axis in range(3):
        front = [slice(None)] * 3
        back = [slice(None)] * 3
        front[axis] = slice(1, None)
        back[axis] = slice(None, -1)
        different = labels[tuple(front)] != labels[tuple(back)]
        boundary[tuple(front)] |= different
        boundary[tuple(back)] |= different
    boundary &= labels > 0
    return boundary


def edt_target(boundary: np.ndarray, threshold: int) -> np.ndarray:
    distance = distance_transform_edt(~boundary)
    np.minimum(distance, threshold, out=distance)
    return ((threshold - distance) / float(threshold)).astype(np.float32, copy=False)


def crop_start(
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


def extract_patch(
    volume: np.ndarray,
    start: tuple[int, int, int],
    roi: tuple[int, int, int],
) -> np.ndarray:
    slices = tuple(slice(offset, offset + width) for offset, width in zip(start, roi))
    patch = volume[slices]
    padding = [(0, max(0, width - size)) for width, size in zip(roi, patch.shape)]
    if any(right > 0 for _, right in padding):
        patch = np.pad(patch, padding, mode="reflect")
    return patch


def strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }


def load_checkpoint(model: torch.nn.Module, path: Path) -> None:
    checkpoint = torch.load(str(path), map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(strip_module_prefix(state_dict), strict=True)


def freeze_encoder(model: SwinUNETR) -> None:
    frozen_prefixes = (
        "swinViT",
        "encoder1",
        "encoder2",
        "encoder3",
        "encoder4",
        "encoder10",
    )
    for name, parameter in model.named_parameters():
        if name.startswith(frozen_prefixes):
            parameter.requires_grad = False


def gt_path(timepoint: int) -> Path:
    return GT_DIR / f"MT_lag-1_Sample1_{timepoint:03d}_segCell.nii.gz"


def raw_path(timepoint: int) -> Path:
    return RAW_DIR / f"{EMBRYO}_{timepoint:03d}_rawMemb.nii.gz"


def load_sample(
    timepoint: int,
    edt_threshold: int,
    training_size: tuple[int, int, int] | None = None,
) -> dict[str, object]:
    labels_path = gt_path(timepoint)
    if not labels_path.is_file():
        raise FileNotFoundError(labels_path)
    labels = load_volume(labels_path, np.int32)
    boundary = boundary_from_labels(labels)
    target = edt_target(boundary, edt_threshold)
    temporal_frames = []
    for adjacent_timepoint in (timepoint - 1, timepoint, timepoint + 1):
        path = raw_path(adjacent_timepoint)
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = load_volume(path, np.float32)
        if frame.shape != labels.shape:
            raise ValueError(
                f"Shape mismatch t{timepoint:03d}: raw {frame.shape}, GT {labels.shape}"
            )
        temporal_frames.append(frame)
    if training_size is not None and tuple(labels.shape) != training_size:
        temporal_frames = [
            resize(
                frame,
                training_size,
                mode="constant",
                cval=0,
                order=1,
                anti_aliasing=True,
                preserve_range=True,
            ).astype(np.float32, copy=False)
            for frame in temporal_frames
        ]
        target = resize(
            target,
            training_size,
            mode="constant",
            cval=0,
            order=1,
            anti_aliasing=True,
            preserve_range=True,
        ).astype(np.float32, copy=False)
    wall_indices = np.flatnonzero(target >= 0.9)
    if not wall_indices.size:
        raise ValueError(f"No cell boundary found at t{timepoint:03d}")
    return {
        "timepoint": timepoint,
        "frames": temporal_frames,
        "target": target,
        "wall_indices": wall_indices,
        "shape": target.shape,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-timepoints", type=int, nargs="+", required=True)
    parser.add_argument("--pretrained", type=Path, default=DEFAULT_PRETRAINED)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps-per-volume", type=int, default=120)
    parser.add_argument("--initial-epoch", type=int, default=0)
    parser.add_argument("--save-epochs", type=int, nargs="*", default=())
    parser.add_argument("--roi-size", type=int, nargs=3, default=(128, 128, 128))
    parser.add_argument("--training-size", type=int, nargs=3)
    parser.add_argument("--lr", type=float, default=1.0e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0e-6)
    parser.add_argument("--edt-threshold", type=int, default=6)
    parser.add_argument("--wall-crop-probability", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--train-all", action="store_true")
    parser.add_argument("--disable-augmentation", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    train_timepoints = tuple(sorted(set(args.train_timepoints)))
    expected_prefix = TRAINABLE_PREFIX[: len(train_timepoints)]
    if train_timepoints != expected_prefix:
        raise ValueError(
            f"Training timepoints must be an early prefix of {TRAINABLE_PREFIX}; "
            f"got {train_timepoints}"
        )
    if args.steps_per_volume < 1:
        raise ValueError("steps-per-volume must be positive")
    if args.initial_epoch < 0:
        raise ValueError("initial-epoch must be non-negative")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    training_size = (
        tuple(int(value) for value in args.training_size)
        if args.training_size is not None
        else None
    )
    samples = [
        load_sample(timepoint, args.edt_threshold, training_size)
        for timepoint in train_timepoints
    ]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    roi = tuple(int(value) for value in args.roi_size)
    model = SwinUNETR(
        img_size=roi,
        in_channels=3,
        out_channels=3,
        feature_size=48,
        use_v2=True,
    )
    load_checkpoint(model, args.pretrained)
    if not args.train_all:
        freeze_encoder(model)
    model.to(device)
    model.train()

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=args.lr, weight_decay=args.weight_decay
    )
    amp_enabled = device.type == "cuda" and not args.no_amp
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    rng = np.random.default_rng(args.seed)
    schedule = np.tile(np.arange(len(samples)), args.steps_per_volume)
    for start in range(0, len(schedule), len(samples)):
        rng.shuffle(schedule[start : start + len(samples)])

    total_steps = len(schedule)
    print(
        f"Training timepoints: {train_timepoints}; device={device}; roi={roi}; "
        f"epochs={args.initial_epoch + 1}-{args.initial_epoch + args.steps_per_volume}; "
        f"steps={total_steps}; amp={amp_enabled}",
        flush=True,
    )
    print(
        f"Trainable parameters: {sum(parameter.numel() for parameter in trainable):,}",
        flush=True,
    )
    for sample in samples:
        frames = sample["frames"]
        print(
            f"  t{int(sample['timepoint']):03d}: shape={sample['shape']}; "
            f"raw_range=({min(float(frame.min()) for frame in frames):.1f}, "
            f"{max(float(frame.max()) for frame in frames):.1f}); "
            f"boundary_voxels={len(sample['wall_indices'])}",
            flush=True,
        )

    history = []
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(path: Path, completed_steps: int, loss_value: float) -> None:
        torch.save(
            {
                "iter": completed_steps,
                "state_dict": model.state_dict(),
                "train_timepoints": train_timepoints,
                "epochs": completed_steps // len(samples),
                "initial_epoch": args.initial_epoch,
                "run_epochs": args.steps_per_volume,
                "steps_per_volume": args.steps_per_volume,
                "train_loss": loss_value,
                "roi_size": roi,
                "edt_threshold": args.edt_threshold,
                "training_size": training_size,
                "augmentation_disabled": args.disable_augmentation,
                "pretrained": str(args.pretrained),
                "encoder_frozen": not args.train_all,
                "seed": args.seed,
            },
            str(path),
        )

    for step, sample_index in enumerate(schedule, start=1):
        sample = samples[int(sample_index)]
        frames = sample["frames"]
        target = sample["target"]
        shape = sample["shape"]
        wall_indices = sample["wall_indices"]
        if rng.random() < args.wall_crop_probability:
            flat_index = int(wall_indices[int(rng.integers(0, len(wall_indices)))])
            center = tuple(int(value) for value in np.unravel_index(flat_index, shape))
        else:
            center = tuple(int(rng.integers(0, size)) for size in shape)
        start = crop_start(shape, roi, center, rng)
        frame_patches = [extract_patch(frame, start, roi) for frame in frames]
        target_patch = extract_patch(target, start, roi)

        if not args.disable_augmentation:
            for axis in range(3):
                if rng.random() < 0.5:
                    frame_patches = [np.flip(frame, axis=axis) for frame in frame_patches]
                    target_patch = np.flip(target_patch, axis=axis)
            intensity_scale = float(rng.uniform(0.9, 1.1))
            intensity_shift = float(rng.uniform(-0.1, 0.1))
            frame_patches = [
                frame * intensity_scale + intensity_shift for frame in frame_patches
            ]

        input_array = np.stack(frame_patches, axis=0).transpose(0, 3, 1, 2)
        target_array = target_patch.transpose(2, 0, 1)[None, ...]
        input_tensor = torch.from_numpy(np.ascontiguousarray(input_array))[None].float().to(device)
        target_tensor = torch.from_numpy(np.ascontiguousarray(target_array))[None].float().to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            prediction = model(input_tensor)[:, 1:2]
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
        loss_value = float(loss.detach().cpu())
        history.append(
            {
                "step": args.initial_epoch * len(samples) + step,
                "timepoint": int(sample["timepoint"]),
                "loss": loss_value,
            }
        )
        if step == 1 or step % 20 == 0 or step == total_steps:
            print(
                f"step {step:04d}/{total_steps} t{int(sample['timepoint']):03d} "
                f"loss={loss_value:.7f}",
                flush=True,
            )
        if step % len(samples) == 0:
            epoch = args.initial_epoch + step // len(samples)
            if epoch in args.save_epochs:
                epoch_path = args.output.with_name(f"model_epoch_{epoch}.pth")
                save_checkpoint(
                    epoch_path,
                    args.initial_epoch * len(samples) + step,
                    loss_value,
                )
                print(f"Saved epoch {epoch} checkpoint: {epoch_path}", flush=True)

    save_checkpoint(
        args.output,
        args.initial_epoch * len(samples) + total_steps,
        history[-1]["loss"],
    )
    history_path = args.output.with_name(f"{args.output.stem}_training_history.csv")
    with history_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("step", "timepoint", "loss"))
        writer.writeheader()
        writer.writerows(history)
    print(f"Saved checkpoint: {args.output}", flush=True)
    print(f"Saved history: {history_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
