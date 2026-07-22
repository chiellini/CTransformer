"""Dataset-level m2nGAN workflows used by the CellAtlas CLI."""

from __future__ import annotations

import math
import os
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from skimage.filters import gaussian
from skimage.transform import resize
from tqdm import tqdm

from .image import resample_to_spacing
from .inference import M2NGANPredictor, M2NGANSettings


def _selected_embryo_dirs(root: Path, embryos: Sequence[str] | None) -> list[Path]:
    if embryos:
        directories = [root / embryo for embryo in embryos]
    else:
        directories = sorted(path for path in root.iterdir() if path.is_dir() and (path / "RawMemb").is_dir())
    missing = [path for path in directories if not path.is_dir()]
    if missing:
        raise FileNotFoundError(f"Embryo directories do not exist: {', '.join(map(str, missing))}")
    return directories


def _place_rawmemb(source: Path, destination: Path, mode: str) -> str:
    if mode == "none" or source.absolute() == destination.absolute():
        return "unchanged"
    if destination.exists() or destination.is_symlink():
        return "existing"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        os.symlink(source.resolve(), destination)
    elif mode == "copy":
        shutil.copy2(source, destination)
    else:
        raise ValueError(f"Unsupported RawMemb placement mode: {mode}")
    return mode


def run_rawmemb_workflow(
    input_root: Path,
    output_root: Path,
    settings: M2NGANSettings,
    embryos: Sequence[str] | None = None,
    limit: int | None = None,
    force: bool = False,
    rawmemb_mode: str = "symlink",
    show_patch_progress: bool = False,
) -> dict[str, int]:
    """Generate canonical CellAtlas RawNuc files directly from RawMemb."""

    input_root = Path(input_root).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input root does not exist: {input_root}")

    jobs: list[tuple[Path, Path, Path]] = []
    for embryo_dir in _selected_embryo_dirs(input_root, embryos):
        rawmemb_files = sorted((embryo_dir / "RawMemb").glob("*_rawMemb.nii.gz"))
        for source_path in rawmemb_files:
            output_embryo = output_root / embryo_dir.name
            destination_rawmemb = output_embryo / "RawMemb" / source_path.name
            output_name = source_path.name.replace("_rawMemb.nii.gz", "_rawNuc.nii.gz")
            jobs.append((source_path, destination_rawmemb, output_embryo / "RawNuc" / output_name))

    if limit is not None:
        jobs = jobs[: max(0, int(limit))]
    if not jobs:
        raise FileNotFoundError(f"No *_rawMemb.nii.gz files found under {input_root}")

    placed = existing_links = 0
    for source_path, destination_rawmemb, _ in jobs:
        placement = _place_rawmemb(source_path, destination_rawmemb, rawmemb_mode)
        if placement in {"copy", "symlink"}:
            placed += 1
        elif placement == "existing":
            existing_links += 1

    pending = [(source, output) for source, _, output in jobs if force or not output.exists()]
    predictor = M2NGANPredictor(settings) if pending else None
    done = 0
    for source_path, _, output_path in tqdm(jobs, desc="RawMemb -> m2nGAN RawNuc"):
        if output_path.exists() and not force:
            continue
        assert predictor is not None
        predictor.predict_nifti(source_path, output_path, show_progress=show_patch_progress)
        done += 1

    return {
        "selected": len(jobs),
        "generated": done,
        "skipped": len(jobs) - done,
        "rawmemb_placed": placed,
        "rawmemb_existing": existing_links,
    }


def collect_segcell_files(source_root: Path, embryos: Sequence[str] | None) -> list[Path]:
    if embryos:
        candidates = []
        for embryo in embryos:
            candidates.extend((source_root / embryo / "SegCell").glob("*_segCell.nii.gz"))
    else:
        candidates = source_root.glob("*/SegCell/*_segCell.nii.gz")
    return sorted(path for path in candidates if path.is_file())


def embryo_timepoint(path: Path) -> tuple[str, str]:
    parts = path.name.split(".")[0].split("_")
    if len(parts) < 2:
        raise ValueError(f"Cannot parse embryo/timepoint from {path}")
    return parts[0], parts[1]


def expected_input_path(segcell_path: Path, directory_name: str) -> Path:
    embryo, timepoint = embryo_timepoint(segcell_path)
    return segcell_path.parents[1] / directory_name / f"{embryo}_{timepoint}_pseudoRawNuc.nii"


def expected_output_path(segcell_path: Path, directory_name: str) -> Path:
    embryo, timepoint = embryo_timepoint(segcell_path)
    return segcell_path.parents[1] / directory_name / f"{embryo}_{timepoint}_rawNuc.nii.gz"


@lru_cache(maxsize=None)
def _center_kernel(radius: int) -> np.ndarray:
    if radius <= 0:
        return np.ones((1, 1, 1), dtype=bool)
    structure = ndimage.generate_binary_structure(3, 1)
    return ndimage.iterate_structure(structure, radius).astype(bool)


@lru_cache(maxsize=None)
def _opened_center_kernel(draw_radius: int, opening_radius: int) -> np.ndarray:
    center = _center_kernel(draw_radius).astype(np.float32)
    if opening_radius <= 0:
        return center
    eroded_radius = int(math.floor(draw_radius - opening_radius * math.sqrt(3)))
    if eroded_radius < 0:
        return np.zeros_like(center, dtype=np.float32)

    inner = np.zeros(center.shape, dtype=bool)
    inner_kernel = _center_kernel(eroded_radius)
    start = (np.asarray(center.shape) - np.asarray(inner_kernel.shape)) // 2
    stop = start + np.asarray(inner_kernel.shape)
    inner[tuple(slice(int(a), int(b)) for a, b in zip(start, stop))] = inner_kernel
    opened = ndimage.distance_transform_edt(~inner) <= opening_radius
    return (opened & center.astype(bool)).astype(np.float32)


def _paste_kernel(target: np.ndarray, center: np.ndarray, kernel: np.ndarray) -> None:
    half = np.asarray(kernel.shape) // 2
    start = center - half
    stop = start + np.asarray(kernel.shape)
    destination_start = np.maximum(start, 0)
    destination_stop = np.minimum(stop, target.shape)
    if np.any(destination_start >= destination_stop):
        return
    source_start = destination_start - start
    source_stop = source_start + (destination_stop - destination_start)
    destination_slices = tuple(slice(int(a), int(b)) for a, b in zip(destination_start, destination_stop))
    source_slices = tuple(slice(int(a), int(b)) for a, b in zip(source_start, source_stop))
    target[destination_slices] = np.maximum(target[destination_slices], kernel[source_slices])


def generate_pseudo_input(segcell_path: Path, pseudo_path: Path) -> None:
    _, timepoint_text = embryo_timepoint(segcell_path)
    timepoint = int(timepoint_text)
    minimum_radius = 16 - math.log2(timepoint + 1) * 1.5
    opening_radius = max(0, int(16 - math.log2(timepoint + 1) * 2))

    source_image = nib.load(str(segcell_path))
    segmented = np.asanyarray(source_image.dataobj).astype(np.int32, copy=False)
    pseudo = np.zeros(segmented.shape, dtype=np.float32)
    for label, label_slice in enumerate(ndimage.find_objects(segmented), start=1):
        if label_slice is None:
            continue
        mask = segmented[label_slice] == label
        volume_size = int(mask.sum())
        if volume_size == 0:
            continue
        radius = int((volume_size * 3 / (4 * math.pi)) ** (1 / 3) + 1)
        if radius < minimum_radius:
            continue
        local_center = np.asarray(np.where(mask), dtype=np.float64).mean(axis=1)
        offset = np.asarray([axis_slice.start for axis_slice in label_slice], dtype=np.float64)
        center = (offset + local_center).astype(int)
        _paste_kernel(pseudo, center, _opened_center_kernel(radius // 2, opening_radius))

    pseudo_path.parent.mkdir(parents=True, exist_ok=True)
    header = source_image.header.copy()
    header.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(pseudo, source_image.affine, header=header), str(pseudo_path))
    resampled = resample_to_spacing(pseudo_path, (1.6, 1.6, 1.6), interpolator="linear")
    sitk.WriteImage(resampled, str(pseudo_path))


def postprocess_output(
    segcell_path: Path,
    output_path: Path,
    postprocess_path: Path,
    sigma: float,
) -> None:
    generated = np.asanyarray(nib.load(str(output_path)).dataobj).astype(np.float32, copy=False)
    if sigma > 0:
        generated = gaussian(generated, sigma=sigma, preserve_range=True)
    reference = nib.load(str(segcell_path))
    resized = resize(
        generated,
        output_shape=reference.shape,
        preserve_range=True,
        order=1,
        anti_aliasing=True,
    )
    postprocess_path.parent.mkdir(parents=True, exist_ok=True)
    header = reference.header.copy()
    header.set_data_dtype(np.uint8)
    nib.save(
        nib.Nifti1Image(np.clip(resized, 0, 255).astype(np.uint8), reference.affine, header=header),
        str(postprocess_path),
    )


def run_segcell_workflow(
    source_root: Path,
    settings: M2NGANSettings,
    embryos: Sequence[str] | None = None,
    limit: int | None = None,
    input_dir_name: str = "_m2nGAN_inputs",
    output_dir_name: str = "RawNuc_m2nGAN",
    postprocess_dir_name: str = "RawNuc_m2nGAN_prediction",
    force_input: bool = False,
    force_output: bool = False,
    force_postprocess: bool = False,
    skip_postprocess: bool = False,
    postprocess_only: bool = False,
    postprocess_sigma: float = 0.0,
    show_patch_progress: bool = False,
) -> dict[str, int]:
    """Generate pseudo nuclei from CellAtlas SegCell volumes."""

    source_root = Path(source_root).expanduser().resolve()
    if postprocess_only and skip_postprocess:
        raise ValueError("postprocess_only cannot be combined with skip_postprocess")
    files = collect_segcell_files(source_root, embryos)
    if limit is not None:
        files = files[: max(0, int(limit))]
    if not files:
        raise FileNotFoundError(f"No *_segCell.nii.gz files found under {source_root}")

    inputs_generated = 0
    for segcell_path in tqdm(files, desc="SegCell -> pseudoRawNuc"):
        pseudo_path = expected_input_path(segcell_path, input_dir_name)
        if pseudo_path.exists() and not force_input:
            continue
        generate_pseudo_input(segcell_path, pseudo_path)
        inputs_generated += 1

    pending_outputs = [
        path
        for path in files
        if force_output or not expected_output_path(path, output_dir_name).exists()
    ]
    predictor = None if postprocess_only or not pending_outputs else M2NGANPredictor(settings)
    outputs_generated = outputs_skipped = postprocessed = postprocess_skipped = 0

    for segcell_path in tqdm(files, desc="m2nGAN pseudoRawNuc -> RawNuc"):
        result_path = expected_output_path(segcell_path, output_dir_name)
        if postprocess_only:
            if not result_path.is_file():
                raise FileNotFoundError(f"Missing m2nGAN output: {result_path}")
            outputs_skipped += 1
        elif result_path.exists() and not force_output:
            outputs_skipped += 1
        else:
            assert predictor is not None
            predictor.predict_nifti(
                expected_input_path(segcell_path, input_dir_name),
                result_path,
                show_progress=show_patch_progress,
            )
            outputs_generated += 1

        if skip_postprocess:
            continue
        postprocess_path = expected_output_path(segcell_path, postprocess_dir_name)
        if postprocess_path.exists() and not force_postprocess:
            postprocess_skipped += 1
            continue
        postprocess_output(segcell_path, result_path, postprocess_path, postprocess_sigma)
        postprocessed += 1

    return {
        "selected": len(files),
        "inputs_generated": inputs_generated,
        "outputs_generated": outputs_generated,
        "outputs_skipped": outputs_skipped,
        "postprocessed": postprocessed,
        "postprocess_skipped": postprocess_skipped,
    }
