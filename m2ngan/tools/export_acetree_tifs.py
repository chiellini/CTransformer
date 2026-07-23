#!/usr/bin/env python3
"""Export generated RawNuc NIfTI volumes as AceTree-style TIFF slices."""

from __future__ import annotations

import argparse
import re
import warnings
from multiprocessing import Pool, cpu_count
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image
from skimage.filters import gaussian
from skimage.transform import resize
from tqdm import tqdm

from .tiff_compat import require_tifffile_version

require_tifffile_version()
import tifffile

warnings.filterwarnings(
    "ignore",
    message="Bi-quadratic interpolation behavior has changed.*",
    category=UserWarning,
)


DEFAULT_SOURCE_ROOT = Path(
    "/home/zelinli6/CellAtlas/OutputData/RunningDataset_new6_Adaptive4SegMemb/"
    "_adaptive_sources/dmfnet_1ch"
)
DEFAULT_DATASOURCE_ROOT = Path("/home/zelinli6/CellAtlas/DataSource")
DEFAULT_EMBRYOS = [
    "260504pie1plc1p1",
    "260504pie1plc1p2",
    "260504pie1plc1p3",
    "260520plc1lin12p1",
    "260520plc1lin12p2",
    "260520plc1lin12p3",
]

TIF_RE = re.compile(r"_L1-t(?P<tp>\d+)-p(?P<slice>\d+)\.tif$", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export m2nGAN RawNuc NIfTI files to AceTree TIFF slices")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--datasource-root", type=Path, default=DEFAULT_DATASOURCE_ROOT)
    parser.add_argument("--input-dir-name", default="RawNuc_m2nGAN_prediction")
    parser.add_argument("--output-dir-name", default="RawNuc_m2nGAN_AceTree")
    parser.add_argument("--embryo", action="append", help="Optional embryo name. May be repeated.")
    parser.add_argument("--limit", type=int, default=None, help="Optional first-N volumes for smoke tests.")
    parser.add_argument("--workers", type=int, default=max(1, min(cpu_count() // 2, 12)))
    parser.add_argument("--sigma", type=float, default=1.5, help="Gaussian sigma before TIFF export.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing TIFF files.")
    return parser.parse_args()


def find_reference_tif_dir(datasource_root: Path, embryo: str) -> Path:
    matches = sorted(datasource_root.rglob(f"{embryo}/tif"))
    if not matches:
        raise FileNotFoundError(f"Cannot find reference tif directory for {embryo} under {datasource_root}")
    return matches[0]


def reference_shape(reference_tif_dir: Path, embryo: str) -> tuple[int, int, int]:
    files = sorted(reference_tif_dir.glob(f"{embryo}_L1-t001-p*.tif"))
    if not files:
        raise FileNotFoundError(f"No t001 reference TIFF files found in {reference_tif_dir}")

    with Image.open(files[0]) as img:
        height, width = img.height, img.width

    max_slice = 0
    for path in files:
        match = TIF_RE.search(path.name)
        if match:
            max_slice = max(max_slice, int(match.group("slice")))
    if max_slice <= 0:
        raise ValueError(f"Cannot parse slice count from {reference_tif_dir}")
    return height, width, max_slice


def collect_jobs(args: argparse.Namespace) -> list[tuple[Path, Path, str, int, tuple[int, int, int], float, bool]]:
    embryos = args.embryo or DEFAULT_EMBRYOS
    jobs = []
    for embryo in embryos:
        ref_dir = find_reference_tif_dir(args.datasource_root, embryo)
        raw_shape = reference_shape(ref_dir, embryo)
        input_dir = args.source_root / embryo / args.input_dir_name
        output_dir = args.source_root / embryo / args.output_dir_name / "tif"
        files = sorted(input_dir.glob(f"{embryo}_*_rawNuc.nii.gz"))
        if not files:
            raise FileNotFoundError(f"No generated RawNuc files found in {input_dir}")
        if args.limit is not None:
            files = files[: args.limit]
        for source_path in files:
            jobs.append((source_path, output_dir, embryo, raw_shape[2], raw_shape, args.sigma, args.force))
    return jobs


def timepoint_from_name(path: Path, embryo: str) -> str:
    stem = path.name.removesuffix(".nii.gz")
    parts = stem.split("_")
    if len(parts) < 2 or parts[0] != embryo:
        raise ValueError(f"Cannot parse timepoint from {path}")
    return parts[1]


def source_index_for_page(page_num: int, source_z: int, target_z: int) -> int:
    """Preserve the legacy z-slice mapping, including page one's -1 index."""

    return int(page_num * source_z / target_z) - 1


def output_paths_for_volume(source_path: Path, output_dir: Path, embryo: str, raw_z: int) -> list[Path]:
    tp = timepoint_from_name(source_path, embryo).zfill(3)
    pad = max(2, len(str(raw_z)))
    return [
        output_dir / f"{embryo}_L1-t{tp}-p{str(raw_z + 1 - page_num).zfill(pad)}.tif"
        for page_num in range(1, raw_z + 1)
    ]


def export_one(job: tuple[Path, Path, str, int, tuple[int, int, int], float, bool]) -> tuple[str, int]:
    source_path, output_dir, embryo, raw_z, raw_shape, sigma, force = job
    height, width, _ = raw_shape
    expected_paths = output_paths_for_volume(source_path, output_dir, embryo, raw_z)
    if not force and all(path.exists() for path in expected_paths):
        return "skipped", raw_z

    volume = np.asanyarray(nib.load(str(source_path)).dataobj).astype(np.float32)
    if sigma > 0:
        volume = gaussian(volume, sigma=sigma, preserve_range=True)

    resized = resize(
        image=volume,
        output_shape=(height, width, volume.shape[-1]),
        preserve_range=True,
        order=2,
        anti_aliasing=True,
    )
    resized = np.clip(resized, 0, 255).astype(np.uint8)

    output_dir.mkdir(parents=True, exist_ok=True)
    source_z = resized.shape[-1]
    written = 0
    for page_num, out_path in enumerate(expected_paths, start=1):
        if not force and out_path.exists():
            continue

        source_index = source_index_for_page(page_num, source_z, raw_z)
        image_array = resized[:, :, source_index].astype(np.uint8)
        tifffile.imwrite(
            out_path,
            image_array,
            byteorder=">",
            imagej=True,
            resolution=(10.981529, 10.981529),
            metadata={
                "size": (width, height),
                "height": height,
                "width": width,
                "use_load_libtiff": False,
                "tile": [("raw", (0, 0, width, height), 396, ("L", 0, 1))],
            },
        )
        written += 1

    return "written", written


def main() -> int:
    args = parse_args()
    jobs = collect_jobs(args)
    print(f"source root: {args.source_root}")
    print(f"input dir name: {args.input_dir_name}")
    print(f"output dir name: {args.output_dir_name}/tif")
    print(f"volumes: {len(jobs)}")
    print(f"workers: {args.workers}")

    written = 0
    skipped = 0
    slices = 0
    with Pool(processes=args.workers) as pool:
        for status, n_slices in tqdm(pool.imap_unordered(export_one, jobs), total=len(jobs), desc="RawNuc NIfTI -> AceTree TIFF"):
            if status == "written":
                written += 1
                slices += n_slices
            elif status == "skipped":
                skipped += 1
            else:
                raise RuntimeError(f"Unknown status: {status}")

    print(f"volumes_written={written}, volumes_skipped={skipped}, slices_written={slices}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
