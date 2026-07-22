#!/usr/bin/env python
"""Quick fine-tune DMFNet_1ch on prepared mouse mTmG boundary targets."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

from networks.DMFNet16 import DMFNet


REPO_ROOT = Path(__file__).resolve().parent


def _load(path: Path, dtype=np.float32) -> np.ndarray:
    return np.asanyarray(nib.load(str(path)).dataobj).astype(dtype, copy=False)


def _edt_target(seg_memb: np.ndarray, threshold: int = 9) -> np.ndarray:
    edt = distance_transform_edt(seg_memb == 0)
    edt[edt > threshold] = threshold
    return ((threshold - edt) / float(threshold)).astype(np.float32, copy=False)


def _crop_pair(raw: np.ndarray, target: np.ndarray, crop_size: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    starts = []
    for dim, crop in zip(raw.shape, crop_size):
        if dim <= crop:
            starts.append(0)
        else:
            starts.append(random.randint(0, dim - crop))
    slices = tuple(slice(start, start + crop) for start, crop in zip(starts, crop_size))
    raw_crop = raw[slices]
    target_crop = target[slices]
    pad_width = [(0, max(0, crop - size)) for crop, size in zip(crop_size, raw_crop.shape)]
    if any(width[1] > 0 for width in pad_width):
        raw_crop = np.pad(raw_crop, pad_width, mode="reflect")
        target_crop = np.pad(target_crop, pad_width, mode="reflect")
    return raw_crop, target_crop


def _to_tensor(volume: np.ndarray, device: torch.device) -> torch.Tensor:
    tensor = torch.from_numpy(volume.transpose(2, 0, 1)[None, None].copy())
    return tensor.float().to(device)


def _load_checkpoint(model: torch.nn.Module, path: Path, device: torch.device) -> None:
    checkpoint = torch.load(str(path), map_location=device)
    state_dict = checkpoint.get("state_dict", checkpoint)
    if any(key.startswith("module.") for key in state_dict):
        state_dict = {key.replace("module.", "", 1): value for key, value in state_dict.items()}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"Loaded DMFNet weights: {path}")
    print(f"  missing={len(missing)} unexpected={len(unexpected)}")


def _collect_samples(train_root: Path) -> list[tuple[str, Path, Path]]:
    raw_dir = train_root / "RawMemb"
    seg_dir = train_root / "SegMemb"
    samples = []
    for raw_path in sorted(raw_dir.glob("*_rawMemb.nii.gz")):
        sample_id = raw_path.name.replace("_rawMemb.nii.gz", "")
        seg_path = seg_dir / f"{sample_id}_segMemb.nii.gz"
        if seg_path.exists():
            samples.append((sample_id, raw_path, seg_path))
    if not samples:
        raise RuntimeError(f"No training pairs found under {train_root}")
    return samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune DMFNet_1ch on mouse mTmG.")
    parser.add_argument("--train-root", type=Path, default=REPO_ROOT / "DataSource/Other Oganism Datasets/Mouse_mTmG_FinetuneData_split10/dmfnet_1ch/training")
    parser.add_argument("--pretrained", type=Path, default=REPO_ROOT / "ckpts/DMFNet/model_last.pth")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "ckpts/Mouse_mTmG_DMFNet1ch_FINETUNE_split10/DMFNet/model_mouse_split10_last.pth")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--crop-size", type=int, nargs=3, default=(96, 96, 96))
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--seed", type=int, default=1024)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    samples = _collect_samples(args.train_root)
    print(f"Training pairs: {len(samples)}")
    print(f"Device: {device}")

    cached = []
    for sample_id, raw_path, seg_path in samples:
        raw = _load(raw_path, np.float32)
        target = _edt_target(_load(seg_path, np.uint8), threshold=9)
        cached.append((sample_id, raw, target))
        print(f"  {sample_id}: shape={raw.shape}, target_max={float(target.max()):.3f}")

    model = DMFNet(in_channels=1, n_first=32, conv_channels=64, groups=16, norm="in", out_class=1).to(device)
    _load_checkpoint(model, args.pretrained, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5, amsgrad=True)
    model.train()

    last_loss = None
    for step in range(1, args.steps + 1):
        sample_id, raw, target = random.choice(cached)
        raw_crop, target_crop = _crop_pair(raw, target, tuple(args.crop_size))
        raw_t = _to_tensor(raw_crop, device)
        target_t = _to_tensor(target_crop, device)
        pred = model(raw_t)
        if not torch.is_tensor(pred):
            pred = pred[0]
        weight = 1.0 + 4.0 * (target_t > 0).float()
        loss = F.mse_loss(torch.log1p(pred.clamp(min=0.0)), torch.log1p(target_t), reduction="none")
        loss = (loss * weight).mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach().cpu())
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(f"step {step:04d}/{args.steps} sample={sample_id} loss={last_loss:.6f}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "iter": args.steps,
        "state_dict": model.state_dict(),
        "optim_dict": optimizer.state_dict(),
        "train_loss": last_loss,
    }, str(args.output))
    print(f"Saved fine-tuned DMFNet checkpoint: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
