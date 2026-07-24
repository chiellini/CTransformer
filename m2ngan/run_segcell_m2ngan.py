#!/usr/bin/env python3
"""Run m2nGAN inference from SegCell volumes.

The original preprocessing code builds pseudo nucleus inputs from SegCell
volumes and then feeds those inputs to the trained m2nGAN generator.  This
wrapper keeps that behavior while making the input/output roots configurable.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.filters import gaussian
from skimage.transform import resize
from tqdm import tqdm

from models import create_model
from options.test_options import TestOptions
from test import inference
from utils.NiftiDataset import resample_sitk_image
from utils.data_io import nib_load, nib_save


DEFAULT_SOURCE_ROOT = Path(
    "/home/zelinli6/CellAtlas/OutputData/RunningDataset_new6_Adaptive4SegMemb/"
    "_adaptive_sources/dmfnet_1ch"
)


def _scalar(value):
    if isinstance(value, (list, tuple)):
        return value[0]
    return value


def parse_wrapper_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate m2nGAN RawNuc images from SegCell volumes")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument(
        "--output-dir-name",
        default="RawNuc_m2nGAN",
        help="Per-embryo output directory name for generated m2nGAN-resolution nucleus images.",
    )
    parser.add_argument(
        "--postprocess-dir-name",
        default="RawNuc_m2nGAN_prediction",
        help="Per-embryo output directory name for resized final nucleus images.",
    )
    parser.add_argument(
        "--input-dir-name",
        default="_m2nGAN_inputs",
        help="Per-embryo directory name for generated pseudoRawNuc inputs.",
    )
    parser.add_argument("--embryo", action="append", help="Optional embryo name. May be repeated.")
    parser.add_argument("--limit", type=int, default=None, help="Optional first-N SegCell volumes for smoke tests.")
    parser.add_argument("--force-input", action="store_true", help="Regenerate existing pseudoRawNuc inputs.")
    parser.add_argument("--force-output", action="store_true", help="Regenerate existing m2nGAN outputs.")
    parser.add_argument("--force-postprocess", action="store_true", help="Regenerate existing resized outputs.")
    parser.add_argument("--skip-postprocess", action="store_true", help="Do not resize outputs back to SegCell shape.")
    parser.add_argument("--postprocess-only", action="store_true", help="Only resize existing m2nGAN outputs.")
    parser.add_argument("--postprocess-sigma", type=float, default=0.0, help="Optional Gaussian sigma before final resizing.")
    parser.add_argument("--patch-batch-size", type=int, default=1, help="Number of 3D patches per GPU batch.")
    parser.add_argument("--show-patch-progress", action="store_true", help="Show per-volume patch inference progress.")
    parser.add_argument("--verbose-inference", action="store_true", help="Print per-volume inference completion lines.")
    return parser.parse_args()


def collect_segcell_files(source_root: Path, embryos: list[str] | None) -> list[Path]:
    if embryos:
        candidates = []
        for embryo in embryos:
            candidates.extend((source_root / embryo / "SegCell").glob("*_segCell.nii.gz"))
    else:
        candidates = source_root.glob("*/SegCell/*_segCell.nii.gz")
    return sorted(p for p in candidates if p.is_file())


def embryo_timepoint(segcell_path: Path) -> tuple[str, str]:
    parts = segcell_path.name.split(".")[0].split("_")
    if len(parts) < 2:
        raise ValueError(f"Cannot parse embryo/timepoint from {segcell_path}")
    return parts[0], parts[1]


def expected_input_path(segcell_path: Path, input_dir_name: str) -> Path:
    embryo, tp = embryo_timepoint(segcell_path)
    return segcell_path.parents[1] / input_dir_name / f"{embryo}_{tp}_pseudoRawNuc.nii"


def expected_output_path(segcell_path: Path, output_dir_name: str) -> Path:
    embryo, tp = embryo_timepoint(segcell_path)
    return segcell_path.parents[1] / output_dir_name / f"{embryo}_{tp}_rawNuc.nii.gz"


def expected_postprocess_path(segcell_path: Path, postprocess_dir_name: str) -> Path:
    embryo, tp = embryo_timepoint(segcell_path)
    return segcell_path.parents[1] / postprocess_dir_name / f"{embryo}_{tp}_rawNuc.nii.gz"


@lru_cache(maxsize=None)
def center_kernel(radius: int) -> np.ndarray:
    if radius <= 0:
        return np.ones((1, 1, 1), dtype=bool)
    structure = ndimage.generate_binary_structure(3, 1)
    return ndimage.iterate_structure(structure, radius).astype(bool)


@lru_cache(maxsize=None)
def opened_center_kernel(draw_radius: int, opening_radius: int) -> np.ndarray:
    center = center_kernel(draw_radius).astype(np.float32)
    if opening_radius <= 0:
        return center

    eroded_radius = int(math.floor(draw_radius - opening_radius * math.sqrt(3)))
    if eroded_radius < 0:
        return np.zeros_like(center, dtype=np.float32)

    inner = np.zeros(center.shape, dtype=bool)
    inner_kernel = center_kernel(eroded_radius)
    start = (np.asarray(center.shape) - np.asarray(inner_kernel.shape)) // 2
    stop = start + np.asarray(inner_kernel.shape)
    inner_slices = tuple(slice(int(a), int(b)) for a, b in zip(start, stop))
    inner[inner_slices] = inner_kernel

    opened = ndimage.distance_transform_edt(~inner) <= opening_radius
    return (opened & center.astype(bool)).astype(np.float32)


def paste_kernel(target: np.ndarray, center: np.ndarray, kernel: np.ndarray) -> None:
    half = np.asarray(kernel.shape) // 2
    start = center - half
    stop = start + np.asarray(kernel.shape)

    dst_start = np.maximum(start, 0)
    dst_stop = np.minimum(stop, target.shape)
    if np.any(dst_start >= dst_stop):
        return

    src_start = dst_start - start
    src_stop = src_start + (dst_stop - dst_start)
    dst_slices = tuple(slice(int(a), int(b)) for a, b in zip(dst_start, dst_stop))
    src_slices = tuple(slice(int(a), int(b)) for a, b in zip(src_start, src_stop))
    target[dst_slices] = np.maximum(target[dst_slices], kernel[src_slices])


def generate_pseudo_input(segcell_path: Path, pseudo_path: Path) -> None:
    embryo, tp = embryo_timepoint(segcell_path)
    timepoint = int(tp)
    min_radius = 16 - math.log2(timepoint + 1) * 1.5
    opening_radius = max(0, int(16 - math.log2(timepoint + 1) * 2))

    seg_cell_arr = nib_load(str(segcell_path)).astype(np.int32, copy=False)
    pseudo = np.zeros(seg_cell_arr.shape, dtype=np.float32)
    objects = ndimage.find_objects(seg_cell_arr)

    for label, label_slice in enumerate(objects, start=1):
        if label_slice is None:
            continue

        sub = seg_cell_arr[label_slice]
        mask = sub == label
        volume_size = int(mask.sum())
        if volume_size == 0:
            continue

        radius = int((volume_size * 3 / (4 * 3.14)) ** (1 / 3) + 1)
        draw_radius = radius // 2
        if radius < min_radius:
            continue

        local_center = np.asarray(np.where(mask), dtype=np.float64).mean(axis=1)
        global_offset = np.asarray([axis_slice.start for axis_slice in label_slice], dtype=np.float64)
        center = (global_offset + local_center).astype(int)
        paste_kernel(pseudo, center, opened_center_kernel(draw_radius, opening_radius))

    pseudo_path.parent.mkdir(parents=True, exist_ok=True)
    nib_save(pseudo, str(pseudo_path))

    image = resample_sitk_image(str(pseudo_path), spacing=(1.6, 1.6, 1.6), interpolator="linear")
    import SimpleITK as sitk

    sitk.WriteImage(image, str(pseudo_path))


def postprocess_output(segcell_path: Path, output_path: Path, postprocess_path: Path, sigma: float) -> None:
    generated = nib_load(str(output_path)).astype(np.float32, copy=False)
    if sigma > 0:
        generated = gaussian(generated, sigma=sigma, preserve_range=True)

    target_shape = nib_load(str(segcell_path)).shape
    resized = resize(
        image=generated,
        output_shape=target_shape,
        preserve_range=True,
        order=1,
        anti_aliasing=True,
    )
    postprocess_path.parent.mkdir(parents=True, exist_ok=True)
    nib_save(np.clip(resized, 0, 255).astype(np.uint8), str(postprocess_path))


def ensure_inputs(segcell_files: list[Path], input_dir_name: str, force: bool) -> int:
    made = 0
    for segcell_path in tqdm(segcell_files, desc="SegCell -> pseudoRawNuc"):
        pseudo_path = expected_input_path(segcell_path, input_dir_name)
        if pseudo_path.exists() and not force:
            continue
        generate_pseudo_input(segcell_path, pseudo_path)
        made += 1
    return made


def main() -> int:
    wrapper_args = parse_wrapper_args()

    segcell_files = collect_segcell_files(wrapper_args.source_root, wrapper_args.embryo)
    if wrapper_args.limit is not None:
        segcell_files = segcell_files[: wrapper_args.limit]
    if not segcell_files:
        raise FileNotFoundError(f"No *_segCell.nii.gz files found under {wrapper_args.source_root}")

    print(f"source root: {wrapper_args.source_root}")
    print(f"segcell files: {len(segcell_files)}")
    print(f"input dir name: {wrapper_args.input_dir_name}")
    print(f"output dir name: {wrapper_args.output_dir_name}")
    if not wrapper_args.skip_postprocess:
        print(f"postprocess dir name: {wrapper_args.postprocess_dir_name}")

    made_inputs = ensure_inputs(segcell_files, wrapper_args.input_dir_name, wrapper_args.force_input)

    if wrapper_args.postprocess_only:
        if wrapper_args.skip_postprocess:
            raise ValueError("--postprocess-only cannot be used with --skip-postprocess")

        postprocessed = 0
        postprocess_skipped = 0
        for segcell_path in tqdm(segcell_files, desc="RawNuc -> prediction"):
            result_path = expected_output_path(segcell_path, wrapper_args.output_dir_name)
            if not result_path.exists():
                raise FileNotFoundError(f"Missing m2nGAN output: {result_path}")

            postprocess_path = expected_postprocess_path(segcell_path, wrapper_args.postprocess_dir_name)
            if postprocess_path.exists() and not wrapper_args.force_postprocess:
                postprocess_skipped += 1
                continue
            postprocess_output(segcell_path, result_path, postprocess_path, wrapper_args.postprocess_sigma)
            postprocessed += 1

        outputs_on_disk = sum(
            1
            for segcell_path in segcell_files
            if expected_output_path(segcell_path, wrapper_args.output_dir_name).exists()
        )
        postprocessed_on_disk = sum(
            1
            for segcell_path in segcell_files
            if expected_postprocess_path(segcell_path, wrapper_args.postprocess_dir_name).exists()
        )
        print(f"inputs_generated={made_inputs}, outputs_done=0, outputs_skipped={outputs_on_disk}")
        print(f"outputs_on_disk_for_selected_files={outputs_on_disk}")
        print(f"postprocessed_done={postprocessed}, postprocessed_skipped={postprocess_skipped}")
        print(f"postprocessed_on_disk_for_selected_files={postprocessed_on_disk}")
        return 0

    # Keep m2nGAN's TestOptions parser from seeing wrapper-only arguments.
    sys.argv = [sys.argv[0]]
    opt = TestOptions().parse()
    model = create_model(opt)
    model.setup(opt)
    model.eval()

    stride_inplane = int(_scalar(opt.stride_inplane))
    stride_layer = int(_scalar(opt.stride_layer))
    patch_size = [int(x) for x in opt.patch_size]

    done = 0
    skipped = 0
    postprocessed = 0
    postprocess_skipped = 0
    for segcell_path in tqdm(segcell_files, desc="m2nGAN pseudoRawNuc -> RawNuc"):
        pseudo_path = expected_input_path(segcell_path, wrapper_args.input_dir_name)
        result_path = expected_output_path(segcell_path, wrapper_args.output_dir_name)
        if result_path.exists() and not wrapper_args.force_output:
            skipped += 1
        else:
            result_path.parent.mkdir(parents=True, exist_ok=True)
            inference(
                model,
                str(pseudo_path),
                str(result_path),
                opt.resample,
                opt.new_resolution,
                patch_size[0],
                patch_size[1],
                patch_size[2],
                stride_inplane,
                stride_layer,
                batch_size=wrapper_args.patch_batch_size,
                show_progress=wrapper_args.show_patch_progress,
                verbose=wrapper_args.verbose_inference,
            )
            done += 1

        if wrapper_args.skip_postprocess:
            continue

        postprocess_path = expected_postprocess_path(segcell_path, wrapper_args.postprocess_dir_name)
        if postprocess_path.exists() and not wrapper_args.force_postprocess:
            postprocess_skipped += 1
            continue
        postprocess_output(segcell_path, result_path, postprocess_path, wrapper_args.postprocess_sigma)
        postprocessed += 1

    outputs_on_disk = sum(
        1
        for segcell_path in segcell_files
        if expected_output_path(segcell_path, wrapper_args.output_dir_name).exists()
    )
    postprocessed_on_disk = sum(
        1
        for segcell_path in segcell_files
        if wrapper_args.skip_postprocess
        or expected_postprocess_path(segcell_path, wrapper_args.postprocess_dir_name).exists()
    )
    print(f"inputs_generated={made_inputs}, outputs_done={done}, outputs_skipped={skipped}")
    print(f"outputs_on_disk_for_selected_files={outputs_on_disk}")
    if not wrapper_args.skip_postprocess:
        print(f"postprocessed_done={postprocessed}, postprocessed_skipped={postprocess_skipped}")
        print(f"postprocessed_on_disk_for_selected_files={postprocessed_on_disk}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
