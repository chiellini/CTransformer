#!/usr/bin/env python3
"""
Convert Zenodo mTmG mouse embryo 4D TIFF to CTransformer RunDataset format.

Input:  4D TIFF (T, Z, Y, X) — membrane tdTomato signal
Output: Per-timepoint .nii.gz files in RunDataset directory layout:

  Mouse_mTmG_RunDataset/
  └─ mTmGEmb/
     ├─ RawMemb/
     │  ├─ mTmGEmb_001_rawMemb.nii.gz
     │  ├─ mTmGEmb_002_rawMemb.nii.gz
     │  └─ ...
     └─ RawNuc/
        ├─ mTmGEmb_001_rawNuc.nii.gz   (matching placeholder for 2ch model)
        └─ ...

The existing sTUNETr checkpoint was trained with in_channels=2 (memb + nuc).
Since mTmG is membrane-only, we put the same membrane data in both channels
as a zero-shot starting point. A proper fine-tune with in_channels=1 is
recommended for production use.
"""

import os
import sys
import argparse
import numpy as np
import tifffile
import nibabel as nib
from pathlib import Path
from tqdm import tqdm


def convert_4d_tiff_to_nifti(
    tiff_path: str,
    output_root: str,
    embryo_name: str = "mTmGEmb",
    dtype_override: type = None,
    use_membrane_as_nuc: bool = True,
    nuc_strategy: str = "copy",  # "copy", "zeros", "sobel"
    t_start: int = 1,
    timepoints: list = None,
):
    """
    Split 4D TIFF (T,Z,Y,X) into per-timepoint 3D .nii.gz for RunDataset.

    Parameters
    ----------
    tiff_path : str
        Path to 4D TIFF file.
    output_root : str
        Root directory for RunDataset layout.
    embryo_name : str
        Embryo identifier used in filenames.
    dtype_override : type, optional
        If set, cast data to this dtype. Otherwise preserves original.
    use_membrane_as_nuc : bool
        If True, also create RawNuc files (needed for 2-channel model input).
    nuc_strategy : str
        "copy"  — identical to RawMemb
        "zeros" — all-zero volume of same shape
        "sobel" — edge-filtered version (membrane edges only)
    t_start : int
        Starting timepoint index (1-based, matching C. elegans convention).
    timepoints : list, optional
        Specific time indices (0-based) to export. If None, exports all.
    """
    print(f"Reading TIFF: {tiff_path}")
    img = tifffile.imread(tiff_path)
    print(f"  Shape: {img.shape}  (T={img.shape[0]}, Z={img.shape[1]}, Y={img.shape[2]}, X={img.shape[3]})")
    print(f"  Dtype: {img.dtype}, Range: [{img.min()}, {img.max()}]")

    if dtype_override is not None:
        img = img.astype(dtype_override)
        print(f"  Cast to: {dtype_override}")

    # Create output directories
    raw_memb_dir = Path(output_root) / embryo_name / "RawMemb"
    raw_nuc_dir = Path(output_root) / embryo_name / "RawNuc"
    raw_memb_dir.mkdir(parents=True, exist_ok=True)
    raw_nuc_dir.mkdir(parents=True, exist_ok=True)

    # Determine which timepoints to export
    if timepoints is not None:
        t_indices = timepoints
    else:
        t_indices = range(img.shape[0])

    tp_width = max(3, len(str(len(t_indices) + t_start)))

    def _build_nuc_volume(memb_vol):
        if nuc_strategy == "copy":
            return memb_vol.copy()
        elif nuc_strategy == "zeros":
            return np.zeros_like(memb_vol)
        elif nuc_strategy == "sobel":
            from scipy.ndimage import sobel
            edge = np.sqrt(
                sobel(memb_vol.astype(float), axis=0) ** 2 +
                sobel(memb_vol.astype(float), axis=1) ** 2 +
                sobel(memb_vol.astype(float), axis=2) ** 2
            )
            return edge.astype(memb_vol.dtype)
        else:
            raise ValueError(f"Unknown nuc_strategy: {nuc_strategy}")

    exported = 0
    for i, t_idx in enumerate(tqdm(t_indices, desc="Exporting timepoints")):
        tp_num = i + t_start
        tp_str = str(tp_num).zfill(tp_width)

        vol_3d = img[t_idx].astype(np.float32)  # nibabel likes float32

        # Reorder from (Z,Y,X) to CTransformer convention
        # CTransformer stores data as (X,Y,Z) in memory, nibabel saves as RAS
        # The original TIFF is (Z,Y,X). We'll save as-is and let transforms handle orientation.
        # nibabel NIfTI: affine matrix maps voxel coords → world coords
        affine = np.eye(4)
        fname_memb = f"{embryo_name}_{tp_str}_rawMemb.nii.gz"
        fpath_memb = raw_memb_dir / fname_memb
        nib.save(nib.Nifti1Image(vol_3d, affine), str(fpath_memb))

        if use_membrane_as_nuc:
            nuc_vol = _build_nuc_volume(vol_3d)
            fname_nuc = f"{embryo_name}_{tp_str}_rawNuc.nii.gz"
            fpath_nuc = raw_nuc_dir / fname_nuc
            nib.save(nib.Nifti1Image(nuc_vol, affine), str(fpath_nuc))

        exported += 1

    print(f"\nDone. Exported {exported} timepoints to:")
    print(f"  {raw_memb_dir}")
    if use_membrane_as_nuc:
        print(f"  {raw_nuc_dir}")

    # Verify
    n_memb = len(list(raw_memb_dir.glob("*.nii.gz")))
    n_nuc = len(list(raw_nuc_dir.glob("*.nii.gz")))
    print(f"  Files: {n_memb} RawMemb, {n_nuc} RawNuc")
    return str(Path(output_root) / embryo_name)


def main():
    parser = argparse.ArgumentParser(
        description="Convert 4D TIFF to CTransformer RunDataset format"
    )
    parser.add_argument("--tiff", required=True, help="Path to 4D TIFF file")
    parser.add_argument("--output-root", required=True, help="Output root for RunDataset layout")
    parser.add_argument("--embryo-name", default="mTmGEmb", help="Embryo identifier")
    parser.add_argument("--nuc-strategy", default="copy",
                        choices=["copy", "zeros", "sobel"],
                        help="How to generate RawNuc channel")
    parser.add_argument("--t-start", type=int, default=1,
                        help="Starting timepoint number (1-based)")
    parser.add_argument("--skip-every", type=int, default=None,
                        help="Export every N-th timepoint (None = all)")
    args = parser.parse_args()

    tiff_path = Path(args.tiff)
    if not tiff_path.exists():
        print(f"ERROR: TIFF file not found: {tiff_path}")
        sys.exit(1)

    timepoints = None
    if args.skip_every and args.skip_every > 1:
        img = tifffile.imread(str(tiff_path))
        timepoints = list(range(0, img.shape[0], args.skip_every))
        print(f"Using every {args.skip_every}-th timepoint: {len(timepoints)} total")

    convert_4d_tiff_to_nifti(
        tiff_path=str(tiff_path),
        output_root=args.output_root,
        embryo_name=args.embryo_name,
        nuc_strategy=args.nuc_strategy,
        t_start=args.t_start,
        timepoints=timepoints,
    )


if __name__ == "__main__":
    main()
