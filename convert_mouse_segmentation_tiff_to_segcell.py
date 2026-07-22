#!/usr/bin/env python3
"""Convert the official mouse mTmG segmentation TIFF to CellAtlas SegCell NIfTI files.

The source file is an ImageJ hyperstack TIFF with metadata:
- slices = z planes per timepoint
- frames = number of timepoints
- channels = 1

This script writes one 3D label volume per timepoint under:
  DataSource/Other Oganism Datasets/Mouse_mTmG_RunDataset_Output/mTmGEmb/SegCell/

Output filenames follow the existing CellAtlas convention:
  mTmGEmb_001_segCell.nii.gz
  mTmGEmb_002_segCell.nii.gz
  ...
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import nibabel as nib
from PIL import Image
from tqdm import tqdm


DEFAULT_ROOT = Path("/home/zelinli6/CellAtlas/DataSource/Other Oganism Datasets")
DEFAULT_SOURCE = DEFAULT_ROOT / "Mouse_mTmG_Embryo" / "segmentation.tif"
DEFAULT_OUTPUT = DEFAULT_ROOT / "Mouse_mTmG_RunDataset_Output" / "mTmGEmb" / "SegCell"
DEFAULT_EMBRYO = "mTmGEmb"


def parse_imagej_description(description: Optional[str]) -> Dict[str, str]:
    info: Dict[str, str] = {}
    if not description:
        return info
    for raw_line in description.splitlines():
        line = raw_line.strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        info[key.strip()] = value.strip()
    return info


def read_page(image: Image.Image, index: int) -> np.ndarray:
    image.seek(index)
    arr = np.array(image)
    if arr.dtype.byteorder == ">":
        arr = arr.byteswap().newbyteorder()
    return arr.astype(np.uint16, copy=False)


def save_volume(volume: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(volume, np.eye(4)), str(output_path))


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert mouse segmentation.tif to SegCell NIfTI files")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Path to segmentation.tif")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Output SegCell directory")
    parser.add_argument("--embryo-name", default=DEFAULT_EMBRYO, help="Embryo name used in filenames")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files")
    args = parser.parse_args()

    source = args.source
    output_dir = args.output_dir
    embryo_name = args.embryo_name

    if not source.exists():
        raise FileNotFoundError(f"Source TIFF not found: {source}")

    with Image.open(str(source)) as img:
        meta = parse_imagej_description(img.tag_v2.get(270))
        total_pages = int(getattr(img, "n_frames", 1))
        slices = int(meta.get("slices", "0") or 0)
        frames = int(meta.get("frames", "0") or 0)
        channels = int(meta.get("channels", "1") or 1)
        imagej_flag = meta.get("ImageJ", "")

        print(f"Source: {source}")
        print(f"  ImageJ: {imagej_flag}")
        print(f"  Total pages: {total_pages}")
        print(f"  Metadata: slices={slices}, frames={frames}, channels={channels}")

        if slices <= 0 and frames > 0 and channels > 0:
            slices = total_pages // (frames * channels)
        elif frames <= 0 and slices > 0 and channels > 0:
            frames = total_pages // (slices * channels)

        if slices <= 0 or frames <= 0:
            raise ValueError("Could not infer slices/frames from TIFF metadata")

        expected_pages = slices * frames * channels
        if expected_pages != total_pages:
            print(
                f"  Warning: expected pages {expected_pages} != actual pages {total_pages}. "
                f"Proceeding with slices={slices}, frames={frames}, channels={channels}."
            )

        if channels != 1:
            raise ValueError(
                f"This converter expects a single-channel label stack, but metadata reports channels={channels}."
            )

        if output_dir.exists():
            existing = list(output_dir.glob("*.nii.gz"))
            if existing and not args.force:
                raise FileExistsError(
                    f"Output directory already contains {len(existing)} NIfTI files: {output_dir}. Use --force to overwrite."
                )

        output_dir.mkdir(parents=True, exist_ok=True)

        width, height = img.size
        print(f"  Page size: {height} x {width}")
        print(f"  Output dir: {output_dir}")

        sample_tps = {0, frames // 2, frames - 1}
        written = 0
        for tp in tqdm(range(frames), desc="Converting SegCell"):
            volume = np.zeros((slices, height, width), dtype=np.uint16)
            base_index = tp * slices * channels
            for z in range(slices):
                page_index = base_index + z * channels
                volume[z] = read_page(img, page_index)

            out_name = f"{embryo_name}_{tp + 1:03d}_segCell.nii.gz"
            out_path = output_dir / out_name
            if out_path.exists() and not args.force:
                raise FileExistsError(f"Refusing to overwrite existing file: {out_path}")
            save_volume(volume, out_path)
            written += 1

            if tp in sample_tps:
                nonzero = int(np.count_nonzero(volume))
                vmax = int(volume.max())
                print(f"  TP{tp + 1:03d}: shape={volume.shape}, nonzero={nonzero}, max={vmax}")

        print(f"\nDone. Wrote {written} SegCell volumes to {output_dir}")

        sample_files = sorted(output_dir.glob("*.nii.gz"))
        if sample_files:
            first = nib.load(str(sample_files[0])).get_fdata()
            last = nib.load(str(sample_files[-1])).get_fdata()
            print(f"  First file: {sample_files[0].name}, shape={first.shape}, labels={len(np.unique(first)) - 1}")
            print(f"  Last  file: {sample_files[-1].name}, shape={last.shape}, labels={len(np.unique(last)) - 1}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
