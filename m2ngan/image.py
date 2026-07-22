"""SimpleITK helpers shared by m2nGAN inference workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import SimpleITK as sitk


INTERPOLATORS = {
    "nearest": sitk.sitkNearestNeighbor,
    "linear": sitk.sitkLinear,
    "gaussian": sitk.sitkGaussian,
    "bspline": sitk.sitkBSpline,
}


def normalize_to_uint8_range(image: sitk.Image) -> sitk.Image:
    """Match the 0-255 normalization used by the original m2nGAN code."""

    image = sitk.Normalize(image)
    return sitk.RescaleIntensity(image, outputMinimum=0.0, outputMaximum=255.0)


def resample_to_spacing(
    image_or_path: sitk.Image | str | Path,
    spacing: Sequence[float],
    interpolator: str = "linear",
    fill_value: float = 0.0,
) -> sitk.Image:
    if isinstance(image_or_path, (str, Path)):
        image = sitk.ReadImage(str(image_or_path))
    else:
        image = image_or_path

    if interpolator not in INTERPOLATORS:
        raise ValueError(f"Unsupported interpolator: {interpolator}")
    new_spacing = tuple(float(value) for value in spacing)
    if len(new_spacing) != image.GetDimension() or any(value <= 0 for value in new_spacing):
        raise ValueError(f"Invalid spacing {new_spacing} for {image.GetDimension()}D image")

    old_size = np.asarray(image.GetSize(), dtype=np.float64)
    old_spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
    new_size = np.maximum(1, np.ceil(old_size * old_spacing / np.asarray(new_spacing))).astype(int)

    resampler = sitk.ResampleImageFilter()
    resampler.SetSize([int(value) for value in new_size])
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetInterpolator(INTERPOLATORS[interpolator])
    resampler.SetDefaultPixelValue(float(fill_value))
    return resampler.Execute(image)


def pad_to_minimum_size(image: sitk.Image, minimum_size: Sequence[int]) -> sitk.Image:
    target_size = tuple(max(current, int(required)) for current, required in zip(image.GetSize(), minimum_size))
    if target_size == image.GetSize():
        return image

    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(target_size)
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputSpacing(image.GetSpacing())
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0.0)
    return resampler.Execute(image)


def image_to_xyz(image: sitk.Image) -> np.ndarray:
    """Convert SimpleITK's z-y-x array order to the model's x-y-z order."""

    return np.transpose(sitk.GetArrayFromImage(image), (2, 1, 0))


def xyz_to_image(array: np.ndarray, reference: sitk.Image) -> sitk.Image:
    image = sitk.GetImageFromArray(np.transpose(array, (2, 1, 0)))
    image.CopyInformation(reference)
    return image


def resample_to_reference(image: sitk.Image, reference: sitk.Image) -> sitk.Image:
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference)
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0.0)
    return resampler.Execute(image)
