#!/usr/bin/env python
"""Native-resolution sliding-window inference for Arabidopsis membrane models."""

from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.inferers import sliding_window_inference

from networks import SwinUNETR
from networks.DMFNet16 import DMFNet


REPO_ROOT = Path(__file__).resolve().parent
RAW_DIR = (
    REPO_ROOT
    / "DataSource/Other Oganism Datasets/Arabidopsis_RunDataset/ArabidopsisEmb/RawMemb"
)


def _normalize(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32, copy=False)
    lo, hi = np.percentile(image, [2, 98])
    return np.clip((image - lo) / max(float(hi - lo), 1.0e-6), 0.0, 1.0).astype(np.float32)


def _load_state(path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(str(path), map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    return {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }


def _build_model(method: str, checkpoint: Path, roi_size: tuple[int, int, int]) -> torch.nn.Module:
    if method == "stunetr":
        model = SwinUNETR(
            img_size=roi_size,
            in_channels=2,
            out_channels=2,
            feature_size=48,
            use_checkpoint=False,
        )
    else:
        model = DMFNet(
            in_channels=1,
            n_first=32,
            conv_channels=64,
            groups=16,
            norm="in",
            out_class=1,
        )
    model.load_state_dict(_load_state(checkpoint), strict=True)
    return model


class _FirstChannelPredictor(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, amp_enabled: bool):
        super().__init__()
        self.model = model
        self.amp_enabled = amp_enabled

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        with torch.cuda.amp.autocast(enabled=self.amp_enabled):
            output = self.model(inputs)
            if not torch.is_tensor(output):
                output = output[0]
            return output[:, :1]


def _parse_ids(value: str) -> list[str]:
    ids = [item.strip().zfill(3) for item in value.split(",") if item.strip()]
    invalid = [item for item in ids if item not in {"001", "002", "003", "004"}]
    if invalid:
        raise ValueError(f"Invalid sample ids: {invalid}")
    return ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infer Arabidopsis SegMemb with a one-shot model.")
    parser.add_argument("--method", required=True, choices=("stunetr", "dmfnet_1ch"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ids", required=True, help="Comma-separated sample ids, e.g. 001,002,003.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--roi-size", type=int, nargs=3, default=None)
    parser.add_argument("--overlap", type=float, default=0.25)
    parser.add_argument("--sw-batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ids = _parse_ids(args.ids)
    default_roi = (128, 128, 128) if args.method == "stunetr" else (96, 96, 96)
    roi_size = tuple(args.roi_size or default_roi)
    if any(value % 32 != 0 for value in roi_size) and args.method == "stunetr":
        raise ValueError(f"sTUNETr ROI must be divisible by 32: {roi_size}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda" and not args.no_amp
    model = _build_model(args.method, args.checkpoint, roi_size).to(device).eval()
    predictor = _FirstChannelPredictor(model, amp_enabled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Method={args.method}; checkpoint={args.checkpoint}; device={device}; "
        f"roi={roi_size}; overlap={args.overlap}; ids={ids}"
    )

    with torch.no_grad():
        for index, sample in enumerate(ids, start=1):
            sample_id = f"ArabidopsisEmb_{sample}"
            raw_path = args.raw_dir / f"{sample_id}_rawMemb.nii.gz"
            output_path = args.output_dir / f"{sample_id}_segMemb.nii.gz"
            if output_path.exists() and not args.force:
                print(f"[{index}/{len(ids)}] skip existing {output_path}")
                continue

            raw_img = nib.load(str(raw_path))
            raw = _normalize(np.asanyarray(raw_img.dataobj))
            channels = 2 if args.method == "stunetr" else 1
            input_tensor = torch.from_numpy(raw)[None, None].float()
            if channels == 2:
                input_tensor = input_tensor.repeat(1, 2, 1, 1, 1)
            print(f"[{index}/{len(ids)}] {sample_id}: shape={raw.shape}", flush=True)
            prediction = sliding_window_inference(
                input_tensor,
                roi_size=roi_size,
                sw_batch_size=args.sw_batch_size,
                predictor=predictor,
                overlap=args.overlap,
                mode="gaussian",
                padding_mode="reflect",
                sw_device=device,
                device=torch.device("cpu"),
                progress=True,
            )
            prediction_np = prediction[0, 0].numpy()
            output = np.rint(np.clip(prediction_np, 0.0, 1.0) * 256.0).astype(np.int16)
            nib.save(nib.Nifti1Image(output, raw_img.affine, raw_img.header), str(output_path))
            print(
                f"    saved {output_path}; min={int(output.min())}, "
                f"max={int(output.max())}, mean={float(output.mean()):.3f}",
                flush=True,
            )
            del input_tensor, prediction, prediction_np, output, raw
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
