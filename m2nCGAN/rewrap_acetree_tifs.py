#!/usr/bin/env python3
"""Rewrap generated pixels in the original microscope TIFF containers."""

from __future__ import annotations

import argparse
import os
import re
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
import tifffile
from tqdm import tqdm

EXPECTED_TIFFFILE_VERSION = "2021.11.2"
if tifffile.__version__ != EXPECTED_TIFFFILE_VERSION:
    raise RuntimeError(
        f"Legacy TIFF rewrap requires tifffile=={EXPECTED_TIFFFILE_VERSION}; "
        f"found {tifffile.__version__}"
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
    parser = argparse.ArgumentParser(
        description="Put generated pixels into byte-compatible copies of original TIFF files"
    )
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--datasource-root", type=Path, default=DEFAULT_DATASOURCE_ROOT)
    parser.add_argument("--input-dir-name", default="RawNuc_m2nGAN_AceTree")
    parser.add_argument("--output-dir-name", default="RawNuc_m2nGAN_AceTree_MatlabCompat")
    parser.add_argument("--embryo", action="append", help="Embryo name; may be repeated")
    parser.add_argument("--timepoint", action="append", type=int, help="Timepoint; may be repeated")
    parser.add_argument("--workers", type=int, default=max(1, min(cpu_count() // 2, 24)))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def find_reference_tif_dir(datasource_root: Path, embryo: str) -> Path:
    matches = sorted(datasource_root.rglob(f"{embryo}/tif"))
    if not matches:
        raise FileNotFoundError(f"Cannot find original TIFF directory for {embryo}")
    return matches[0]


def collect_jobs(args: argparse.Namespace) -> list[tuple[Path, Path, Path, bool]]:
    selected_timepoints = set(args.timepoint or [])
    jobs = []
    for embryo in args.embryo or DEFAULT_EMBRYOS:
        input_dir = args.source_root / embryo / args.input_dir_name / "tif"
        output_dir = args.source_root / embryo / args.output_dir_name / "tif"
        reference_dir = find_reference_tif_dir(args.datasource_root, embryo)

        for source_path in sorted(input_dir.glob(f"{embryo}_L1-t*-p*.tif")):
            match = TIF_RE.search(source_path.name)
            if not match:
                continue
            if selected_timepoints and int(match.group("tp")) not in selected_timepoints:
                continue
            reference_path = reference_dir / source_path.name
            if not reference_path.is_file():
                raise FileNotFoundError(f"Missing original TIFF template: {reference_path}")
            jobs.append((source_path, reference_path, output_dir / source_path.name, args.force))

    if not jobs:
        raise FileNotFoundError("No TIFF files matched the requested embryos and timepoints")
    return jobs


def rewrap_one(job: tuple[Path, Path, Path, bool]) -> str:
    source_path, reference_path, output_path, force = job
    if output_path.exists() and not force:
        return "skipped"

    pixels = np.asarray(tifffile.imread(source_path))
    with tifffile.TiffFile(reference_path) as tif:
        page = tif.pages[0]
        offsets = tuple(page.dataoffsets)
        bytecounts = tuple(page.databytecounts)
        if int(page.compression) != 1 or page.bitspersample != 8 or page.samplesperpixel != 1:
            raise ValueError(f"Reference must be uncompressed 8-bit grayscale TIFF: {reference_path}")
        if pixels.shape != page.shape or pixels.dtype != np.uint8:
            raise ValueError(
                f"Pixel format mismatch for {source_path}: {pixels.shape}/{pixels.dtype} "
                f"!= {page.shape}/uint8"
            )

    pixel_bytes = pixels.tobytes(order="C")
    if sum(bytecounts) != len(pixel_bytes):
        raise ValueError(f"Reference strip sizes do not match image bytes: {reference_path}")

    container = bytearray(reference_path.read_bytes())
    cursor = 0
    for offset, bytecount in zip(offsets, bytecounts):
        container[offset : offset + bytecount] = pixel_bytes[cursor : cursor + bytecount]
        cursor += bytecount

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    temporary_path.write_bytes(container)
    os.replace(temporary_path, output_path)
    return "written"


def main() -> int:
    args = parse_args()
    jobs = collect_jobs(args)
    print(f"files={len(jobs)}, workers={args.workers}")
    print(f"output_dir_name={args.output_dir_name}/tif")

    written = 0
    skipped = 0
    with Pool(processes=args.workers) as pool:
        for status in tqdm(
            pool.imap_unordered(rewrap_one, jobs), total=len(jobs), desc="Original TIFF rewrap"
        ):
            if status == "written":
                written += 1
            else:
                skipped += 1

    print(f"written={written}, skipped={skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
