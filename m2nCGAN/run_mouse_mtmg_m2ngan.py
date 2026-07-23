#!/usr/bin/env python3
"""Run m2nGAN pseudo-nucleus inference on the Mouse mTmG running dataset.

Creates a ready-to-use running dataset with original RawMemb symlinked and m2nGAN
outputs written as RawNuc volumes.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from tqdm import tqdm

from models import create_model
from options.test_options import TestOptions
from test import inference


DEFAULT_INPUT_ROOT = Path(
    "/home/zelinli6/CellAtlas/DataSource/Other Oganism Datasets/Mouse_mTmG_RunDataset"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/home/zelinli6/CellAtlas/DataSource/Other Oganism Datasets/Mouse_mTmG_RunDataset_m2nGAN"
)


def _scalar(value):
    if isinstance(value, (list, tuple)):
        return value[0]
    return value


def parse_wrapper_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate m2nGAN pseudo nuclei for Mouse mTmG")
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--embryo", default="mTmGEmb")
    parser.add_argument("--limit", type=int, default=None, help="Optional first-N volumes for smoke tests")
    parser.add_argument("--force", action="store_true", help="Overwrite existing RawNuc outputs")
    parser.add_argument("--no-link-rawmemb", action="store_true", help="Do not symlink RawMemb into output dataset")
    return parser.parse_args()


def link_rawmemb(files: list[Path], output_rawmemb_dir: Path) -> None:
    output_rawmemb_dir.mkdir(parents=True, exist_ok=True)
    for src in files:
        dst = output_rawmemb_dir / src.name
        if dst.exists() or dst.is_symlink():
            continue
        os.symlink(src, dst)


def main() -> int:
    wrapper_args = parse_wrapper_args()

    # Keep m2nGAN's TestOptions parser from seeing wrapper-only arguments.
    sys.argv = [sys.argv[0]]
    opt = TestOptions().parse()

    input_rawmemb_dir = wrapper_args.input_root / wrapper_args.embryo / "RawMemb"
    output_embryo_dir = wrapper_args.output_root / wrapper_args.embryo
    output_rawmemb_dir = output_embryo_dir / "RawMemb"
    output_rawnuc_dir = output_embryo_dir / "RawNuc"
    output_rawnuc_dir.mkdir(parents=True, exist_ok=True)

    rawmemb_files = sorted(input_rawmemb_dir.glob("*_rawMemb.nii.gz"))
    if wrapper_args.limit is not None:
        rawmemb_files = rawmemb_files[: wrapper_args.limit]
    if not rawmemb_files:
        raise FileNotFoundError(f"No *_rawMemb.nii.gz files found in {input_rawmemb_dir}")

    if not wrapper_args.no_link_rawmemb:
        link_rawmemb(rawmemb_files, output_rawmemb_dir)

    print(f"input RawMemb:  {input_rawmemb_dir}")
    print(f"output dataset: {output_embryo_dir}")
    print(f"files:          {len(rawmemb_files)}")
    print(f"checkpoint dir: {Path(opt.checkpoints_dir) / opt.name}")

    model = create_model(opt)
    model.setup(opt)
    model.eval()

    stride_inplane = int(_scalar(opt.stride_inplane))
    stride_layer = int(_scalar(opt.stride_layer))
    patch_size = [int(x) for x in opt.patch_size]

    done = 0
    skipped = 0
    for image_path in tqdm(rawmemb_files, desc="m2nGAN membrane -> pseudo nucleus"):
        stem = image_path.name.replace("_rawMemb.nii.gz", "")
        result_path = output_rawnuc_dir / f"{stem}_rawNuc.nii.gz"
        if result_path.exists() and not wrapper_args.force:
            skipped += 1
            continue
        inference(
            model,
            str(image_path),
            str(result_path),
            opt.resample,
            opt.new_resolution,
            patch_size[0],
            patch_size[1],
            patch_size[2],
            stride_inplane,
            stride_layer,
            batch_size=1,
        )
        done += 1

    print(f"done={done}, skipped={skipped}, RawNuc files_on_disk={len(list(output_rawnuc_dir.glob('*_rawNuc.nii.gz')))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
