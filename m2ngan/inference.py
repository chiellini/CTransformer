"""Programmatic m2nGAN model loading and sliding-window NIfTI inference."""

from __future__ import annotations

import itertools
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import SimpleITK as sitk
import torch
from tqdm import tqdm

from .image import (
    image_to_xyz,
    normalize_to_uint8_range,
    pad_to_minimum_size,
    resample_to_reference,
    resample_to_spacing,
    xyz_to_image,
)
from .models import networks3D


def default_checkpoint() -> Path:
    return Path(__file__).resolve().parents[1] / "ckpts" / "m2nCGAN" / "experiment_name" / "latest_net_G_A_pre.pth"


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve a device, preferring physical GPU 2 when it is visible."""

    requested = str(requested).strip().lower()
    if requested == "auto":
        if not torch.cuda.is_available():
            return torch.device("cpu")
        # With CUDA_VISIBLE_DEVICES set, indices are remapped; use 0 for a
        # restricted view and physical GPU 2 for an unrestricted 4-GPU host.
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        index = 0 if visible_devices else (2 if torch.cuda.device_count() > 2 else 0)
        return torch.device(f"cuda:{index}")

    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {requested}")
        index = device.index or 0
        if index >= torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA device {index} requested, but only {torch.cuda.device_count()} device(s) are visible"
            )
    return device


def _triple(values: Sequence[int | float], name: str, cast) -> tuple:
    if len(values) != 3:
        raise ValueError(f"{name} must contain exactly three values")
    result = tuple(cast(value) for value in values)
    if any(value <= 0 for value in result):
        raise ValueError(f"{name} values must be positive: {result}")
    return result


@dataclass(frozen=True)
class M2NGANSettings:
    checkpoint: Path = default_checkpoint()
    device: str = "auto"
    patch_size: tuple[int, int, int] = (128, 128, 64)
    stride: tuple[int, int, int] = (32, 32, 32)
    batch_size: int = 1
    resample: bool = False
    resolution: tuple[float, float, float] = (0.45, 0.45, 0.45)
    input_channels: int = 1
    output_channels: int = 1
    generator_filters: int = 64
    generator: str = "resnet_9blocks"
    norm: str = "instance"

    def validated(self) -> "M2NGANSettings":
        checkpoint = Path(self.checkpoint).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"m2nGAN checkpoint does not exist: {checkpoint}")
        patch_size = _triple(self.patch_size, "patch_size", int)
        stride = _triple(self.stride, "stride", int)
        resolution = _triple(self.resolution, "resolution", float)
        if any(size % 4 for size in patch_size):
            raise ValueError(f"patch_size must be divisible by 4 for the ResNet generator: {patch_size}")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        return M2NGANSettings(
            checkpoint=checkpoint,
            device=self.device,
            patch_size=patch_size,
            stride=stride,
            batch_size=int(self.batch_size),
            resample=bool(self.resample),
            resolution=resolution,
            input_channels=int(self.input_channels),
            output_channels=int(self.output_channels),
            generator_filters=int(self.generator_filters),
            generator=self.generator,
            norm=self.norm,
        )


def _extract_state_dict(checkpoint: object) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, dict):
        raise TypeError("m2nGAN checkpoint must contain a state dictionary")
    return {
        key.removeprefix("module."): value
        for key, value in checkpoint.items()
        if isinstance(value, torch.Tensor)
    }


def load_generator(settings: M2NGANSettings) -> tuple[torch.nn.Module, torch.device]:
    settings = settings.validated()
    device = resolve_device(settings.device)
    model = networks3D.define_G(
        settings.input_channels,
        settings.output_channels,
        settings.generator_filters,
        settings.generator,
        settings.norm,
        use_dropout=False,
        init_type="normal",
        init_gain=0.02,
        gpu_ids=[],
    )
    checkpoint = torch.load(str(settings.checkpoint), map_location="cpu")
    model.load_state_dict(_extract_state_dict(checkpoint), strict=True)
    model.to(device)
    model.eval()
    return model, device


def axis_starts(length: int, patch: int, stride: int) -> list[int]:
    if length <= patch:
        return [0]
    starts = list(range(0, length - patch + 1, stride))
    last = length - patch
    if starts[-1] != last:
        starts.append(last)
    return starts


def patch_coordinates(
    shape: Sequence[int], patch_size: Sequence[int], stride: Sequence[int]
) -> list[tuple[slice, slice, slice]]:
    starts = [axis_starts(length, patch, step) for length, patch, step in zip(shape, patch_size, stride)]
    return [
        tuple(slice(start, start + patch) for start, patch in zip(origin, patch_size))
        for origin in itertools.product(*starts)
    ]


def _batched(items: Sequence, batch_size: int) -> Iterable[Sequence]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


class M2NGANPredictor:
    """Load the generator once and reuse it across multiple 3D volumes."""

    def __init__(self, settings: M2NGANSettings):
        self.settings = settings.validated()
        self.model, self.device = load_generator(self.settings)

    def predict_nifti(
        self,
        image_path: str | Path,
        result_path: str | Path,
        show_progress: bool = False,
    ) -> Path:
        image_path = Path(image_path)
        result_path = Path(result_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"m2nGAN input does not exist: {image_path}")

        original = sitk.ReadImage(str(image_path), outputPixelType=sitk.sitkFloat32)
        image = normalize_to_uint8_range(original)
        if self.settings.resample:
            image = resample_to_spacing(image, self.settings.resolution, interpolator="linear")
        inference_reference = image
        padded = pad_to_minimum_size(image, self.settings.patch_size)
        volume = image_to_xyz(padded).astype(np.float32, copy=False)

        coordinates = patch_coordinates(volume.shape, self.settings.patch_size, self.settings.stride)
        prediction_sum = np.zeros(volume.shape, dtype=np.float32)
        prediction_weight = np.zeros(volume.shape, dtype=np.float32)
        batches = list(_batched(coordinates, self.settings.batch_size))

        for batch_coordinates in tqdm(
            batches,
            desc=f"m2nGAN patches: {image_path.name}",
            disable=not show_progress,
        ):
            patches = np.stack([volume[coordinate] for coordinate in batch_coordinates], axis=0)
            tensor = torch.from_numpy(((patches - 127.5) / 127.5)[:, np.newaxis]).float().to(self.device)
            with torch.no_grad():
                predicted = self.model(tensor)
            predicted_np = predicted[:, 0].detach().cpu().numpy() * 127.5 + 127.5

            for coordinate, patch_prediction in zip(batch_coordinates, predicted_np):
                prediction_sum[coordinate] += patch_prediction
                prediction_weight[coordinate] += 1.0

        if np.any(prediction_weight == 0):
            raise RuntimeError(f"Sliding-window inference left uncovered voxels for {image_path}")
        prediction = prediction_sum / prediction_weight + 0.01
        original_size = inference_reference.GetSize()
        prediction = prediction[: original_size[0], : original_size[1], : original_size[2]]
        result_image = xyz_to_image(prediction.astype(np.float32, copy=False), inference_reference)
        if self.settings.resample:
            result_image = resample_to_reference(result_image, original)

        result_path.parent.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(result_image, str(result_path))
        return result_path
