"""Cross-domain volume adapter utilities.

These helpers are deliberately model agnostic. They adapt arrays in memory for
evaluation or inference wrappers without modifying the source dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class AdaptationReport:
    """Metadata describing an in-memory domain adaptation operation."""

    source_axes: str
    target_axes: str
    source_spacing: tuple[float, ...] | None
    target_spacing: tuple[float, ...] | None
    percentile_low: float | None
    percentile_high: float | None
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]


def canonicalize_axis_order(
    volume: np.ndarray,
    source_axes: str,
    target_axes: str = "ZYX",
) -> np.ndarray:
    """Return `volume` with axes transposed into `target_axes` order.

    `source_axes` and `target_axes` must contain the same spatial axis labels,
    e.g. source `XYZ` to target `ZYX`. Non-spatial singleton channel/time axes
    should be removed by the caller before using this helper.
    """

    source_axes = source_axes.upper()
    target_axes = target_axes.upper()
    if sorted(source_axes) != sorted(target_axes):
        raise ValueError(
            f"source_axes and target_axes must contain the same labels: "
            f"{source_axes!r} vs {target_axes!r}"
        )
    if volume.ndim != len(source_axes):
        raise ValueError(
            f"volume.ndim={volume.ndim} does not match source_axes={source_axes!r}"
        )
    order = [source_axes.index(axis) for axis in target_axes]
    return np.transpose(volume, axes=order)


def percentile_normalize(
    volume: np.ndarray,
    lower: float = 1.0,
    upper: float = 99.8,
    eps: float = 1e-6,
) -> np.ndarray:
    """Normalize intensities to [0, 1] using robust percentiles."""

    if not 0.0 <= lower < upper <= 100.0:
        raise ValueError("percentiles must satisfy 0 <= lower < upper <= 100")
    arr = volume.astype(np.float32, copy=False)
    low, high = np.percentile(arr, [lower, upper])
    if float(high - low) < eps:
        return np.zeros_like(arr, dtype=np.float32)
    arr = (arr - low) / float(high - low)
    return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)


def resample_to_spacing(
    volume: np.ndarray,
    source_spacing: Sequence[float],
    target_spacing: Sequence[float],
    order: int = 1,
) -> np.ndarray:
    """Resample `volume` from `source_spacing` to `target_spacing`.

    Spacing order must match the current array axis order. Use interpolation
    order 0 for label volumes and order 1 or 3 for intensity volumes.
    """

    if len(source_spacing) != volume.ndim or len(target_spacing) != volume.ndim:
        raise ValueError("spacing lengths must match volume.ndim")
    if any(float(v) <= 0.0 for v in source_spacing):
        raise ValueError("source spacing values must be positive")
    if any(float(v) <= 0.0 for v in target_spacing):
        raise ValueError("target spacing values must be positive")

    from scipy.ndimage import zoom

    zoom_factors = [
        float(src) / float(dst) for src, dst in zip(source_spacing, target_spacing)
    ]
    return zoom(volume, zoom=zoom_factors, order=order)


def adapt_volume(
    volume: np.ndarray,
    source_axes: str,
    target_axes: str = "ZYX",
    source_spacing: Sequence[float] | None = None,
    target_spacing: Sequence[float] | None = None,
    normalize_percentiles: tuple[float, float] | None = (1.0, 99.8),
    interpolation_order: int = 1,
) -> tuple[np.ndarray, AdaptationReport]:
    """Apply axis, spacing, and percentile normalization in a fixed order."""

    input_shape = tuple(int(v) for v in volume.shape)
    adapted = canonicalize_axis_order(volume, source_axes, target_axes)

    reordered_source_spacing: tuple[float, ...] | None = None
    if source_spacing is not None:
        source_axes_upper = source_axes.upper()
        target_axes_upper = target_axes.upper()
        spacing_by_axis = {
            axis: float(spacing)
            for axis, spacing in zip(source_axes_upper, source_spacing)
        }
        reordered_source_spacing = tuple(spacing_by_axis[axis] for axis in target_axes_upper)

    normalized_low = normalized_high = None
    if target_spacing is not None:
        if reordered_source_spacing is None:
            raise ValueError("source_spacing is required when target_spacing is set")
        adapted = resample_to_spacing(
            adapted,
            source_spacing=reordered_source_spacing,
            target_spacing=target_spacing,
            order=interpolation_order,
        )

    if normalize_percentiles is not None:
        normalized_low, normalized_high = normalize_percentiles
        adapted = percentile_normalize(adapted, normalized_low, normalized_high)

    report = AdaptationReport(
        source_axes=source_axes.upper(),
        target_axes=target_axes.upper(),
        source_spacing=reordered_source_spacing,
        target_spacing=tuple(float(v) for v in target_spacing)
        if target_spacing is not None
        else None,
        percentile_low=normalized_low,
        percentile_high=normalized_high,
        input_shape=input_shape,
        output_shape=tuple(int(v) for v in adapted.shape),
    )
    return adapted, report
