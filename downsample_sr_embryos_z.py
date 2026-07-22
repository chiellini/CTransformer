#!/usr/bin/env python3
"""
Downsample SREmbryos NIfTI volumes on z-axis and overwrite originals.

Default behavior:
- root: /home/cimda/Documents/zelinli_code/CellAtlas/DataSource/SREmbryos
- pattern: *_rawMemb_sr_x4.nii.gz
- z downsample factor: 4
- overwrite in place

Extra behavior:
- Skip files that are already downsampled.
- If a file is corrupted, try recovering from sibling RawMemb file.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional, Tuple

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom


DEFAULT_ROOT = Path("/home/cimda/Documents/zelinli_code/CellAtlas/DataSource/SREmbryos")
DEFAULT_PATTERN = "*_rawMemb_sr_x4.nii.gz"
DEFAULT_FACTOR = 4.0
TAG_PREFIX = "z_downsampled_x"


def _build_tmp_output_path(path: Path) -> Path:
    name = path.name
    if name.endswith(".nii.gz"):
        tmp_name = name[:-7] + ".tmp.nii.gz"
    elif name.endswith(".nii"):
        tmp_name = name[:-4] + ".tmp.nii"
    else:
        tmp_name = name + ".tmp.nii.gz"
    return path.with_name(tmp_name)


def _extract_embryo_tp(path: Path) -> Tuple[Optional[str], Optional[str]]:
    parts = path.name.split("_")
    if len(parts) < 2:
        return None, None
    return parts[0], parts[1]


def _repair_candidates(path: Path) -> list[Path]:
    embryo, tp = _extract_embryo_tp(path)
    if embryo is None or tp is None:
        return []
    target_name = f"{embryo}_{tp}_rawMemb.nii.gz"
    candidates = [path.parent / "RawMemb" / target_name, DEFAULT_ROOT / embryo / "RawMemb" / target_name]

    out = []
    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        out.append(candidate)
    return out


def _read_header_descrip(header: nib.Nifti1Header) -> str:
    raw = header.get("descrip", b"")
    if isinstance(raw, np.ndarray):
        raw = raw.tobytes()
    if isinstance(raw, bytes):
        return raw.decode("latin1", errors="ignore").strip("\x00").strip()
    return str(raw).strip()


def _mark_downsampled(header: nib.Nifti1Header, factor: float) -> None:
    token = f"{TAG_PREFIX}{factor:g}"
    desc = _read_header_descrip(header)
    if token in desc:
        return
    merged = f"{desc};{token}".strip(";")
    header["descrip"] = merged[:79]


def _is_marked_downsampled(img: nib.Nifti1Image, factor: float) -> bool:
    token = f"{TAG_PREFIX}{factor:g}"
    return token in _read_header_descrip(img.header)


def _target_z(in_z: int, factor: float) -> int:
    return max(1, int(round(float(in_z) / float(factor))))


def _resize_to_target_z(data: np.ndarray, target_z: int, order: int) -> np.ndarray:
    if data.ndim < 3:
        raise ValueError(f"Expected >=3D volume, got shape {data.shape}")
    if int(data.shape[2]) == int(target_z):
        return data
    zoom_factors = [1.0] * data.ndim
    zoom_factors[2] = float(target_z) / float(data.shape[2])
    return zoom(data, zoom=zoom_factors, order=order, mode="nearest", prefilter=(order > 1))


def _cast_like(original_dtype: np.dtype, arr: np.ndarray) -> np.ndarray:
    if np.issubdtype(original_dtype, np.integer):
        info = np.iinfo(original_dtype)
        arr = np.rint(arr)
        arr = np.clip(arr, info.min, info.max)
    return arr.astype(original_dtype, copy=False)


def _update_affine_and_header(img: nib.Nifti1Image, z_spacing_scale: float) -> tuple[np.ndarray, nib.Nifti1Header]:
    affine = img.affine.copy()
    # Scale z spacing to preserve physical size in world coordinates.
    affine[:3, 2] *= z_spacing_scale

    header = img.header.copy()
    zooms = list(header.get_zooms())
    if len(zooms) >= 3:
        zooms[2] = float(zooms[2]) * z_spacing_scale
        header.set_zooms(tuple(zooms))
    return affine, header


def _load_reference_shape(path: Path) -> tuple[Optional[Tuple[int, ...]], Optional[Path]]:
    for candidate in _repair_candidates(path):
        if not candidate.exists():
            continue
        try:
            return tuple(nib.load(str(candidate)).shape), candidate
        except Exception:
            continue
    return None, None


def _load_raw_nuc_shape(path: Path) -> tuple[Optional[Tuple[int, ...]], Optional[Path]]:
    embryo, tp = _extract_embryo_tp(path)
    if embryo is None or tp is None:
        return None, None

    nuc_name = f"{embryo}_{tp}_rawNuc.nii.gz"
    candidates = [path.parent / "RawNuc" / nuc_name, DEFAULT_ROOT / embryo / "RawNuc" / nuc_name]
    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            return tuple(nib.load(str(candidate)).shape), candidate
        except Exception:
            continue
    return None, None


def process_one_file(path: Path, factor: float, order: int, dry_run: bool = False, force: bool = False) -> tuple[str, str]:
    tmp_path = None
    try:
        img = nib.load(str(path))
        in_shape = tuple(img.shape)
        if len(in_shape) < 3:
            return "error", f"ERROR {path}: invalid shape {in_shape}"

        ref_shape, ref_path = _load_reference_shape(path)
        this_target_z = _target_z(in_shape[2], factor)

        if not force:
            if _is_marked_downsampled(img, factor):
                return "skip", f"SKIP {path.name}: already tagged as downsampled"

            if ref_shape is not None:
                ref_target_z = _target_z(ref_shape[2], factor)
                if in_shape[2] == ref_target_z:
                    return "skip", (
                        f"SKIP {path.name}: already downsampled "
                        f"(z={in_shape[2]}, ref_z={ref_shape[2]}, factor={factor:g})"
                    )

            # Domain-specific safeguard for this dataset:
            # if SR z is already not larger than RawNuc z, it is already reduced.
            nuc_shape, nuc_path = _load_raw_nuc_shape(path)
            if nuc_shape is not None and in_shape[2] <= nuc_shape[2]:
                return "skip", (
                    f"SKIP {path.name}: already downsampled "
                    f"(z={in_shape[2]}, raw_nuc_z={nuc_shape[2]}, ref={nuc_path.name})"
                )

        source_img = img
        source_data = None
        source_note = ""

        try:
            source_data = np.asanyarray(img.dataobj)
        except Exception as exc:
            for candidate in _repair_candidates(path):
                try:
                    if candidate.resolve() == path.resolve():
                        continue
                except Exception:
                    pass
                if not candidate.exists():
                    continue
                try:
                    candidate_img = nib.load(str(candidate))
                    candidate_data = np.asanyarray(candidate_img.dataobj)
                    source_img = candidate_img
                    source_data = candidate_data
                    source_note = f" (repaired from {candidate.name})"
                    break
                except Exception:
                    continue
            if source_data is None:
                return "skip", (
                    f"SKIP {path.name}: corrupted source data and no valid repair source "
                    f"({exc})"
                )

        source_shape = tuple(source_data.shape)
        if len(source_shape) < 3:
            return "error", f"ERROR {path}: invalid source shape {source_shape}"

        # If data source differs from target file (repair mode), still produce the
        # expected target z inferred from target header.
        if source_shape[2] < this_target_z:
            return "error", (
                f"ERROR {path}: source z={source_shape[2]} is smaller than target z={this_target_z}, "
                "refusing to upsample"
            )

        out = _resize_to_target_z(source_data.astype(np.float32, copy=False), target_z=this_target_z, order=order)
        out = _cast_like(source_data.dtype, out)

        z_spacing_scale = float(source_shape[2]) / float(out.shape[2])
        affine, header = _update_affine_and_header(source_img, z_spacing_scale=z_spacing_scale)
        _mark_downsampled(header, factor=factor)
        out_img = nib.Nifti1Image(out, affine=affine, header=header)

        if dry_run:
            return "ok", f"[DRY-RUN] {path.name}: {source_shape} -> {out.shape}{source_note}"

        # Backward-compat cleanup for old temporary naming (*.nii.gz.tmp).
        old_tmp_path = path.with_suffix(path.suffix + ".tmp")
        if old_tmp_path.exists():
            old_tmp_path.unlink()

        # Keep valid NIfTI extension so nibabel can infer file type.
        tmp_path = _build_tmp_output_path(path)
        if tmp_path.exists():
            tmp_path.unlink()

        nib.save(out_img, str(tmp_path))
        os.replace(str(tmp_path), str(path))

        ref_info = f", ref={ref_path.name}" if ref_path is not None else ""
        return "ok", f"{path.name}: {source_shape} -> {out.shape}{source_note}{ref_info}"
    except Exception as exc:
        if tmp_path is not None and Path(tmp_path).exists():
            Path(tmp_path).unlink()
        return "error", f"ERROR {path}: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Downsample SREmbryos z-axis and overwrite files.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Root directory to search.")
    parser.add_argument("--pattern", type=str, default=DEFAULT_PATTERN, help="Glob pattern to match files.")
    parser.add_argument("--factor", type=float, default=DEFAULT_FACTOR, help="Z downsample factor (>1).")
    parser.add_argument(
        "--order",
        type=int,
        default=1,
        choices=[0, 1, 2, 3, 4, 5],
        help="Interpolation order (1=linear, 0=nearest for labels).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Only print planned changes.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Process files even if already downsampled detection says skip.",
    )
    args = parser.parse_args()

    if args.factor <= 1:
        raise ValueError("`--factor` must be > 1.")
    if not args.root.exists():
        raise FileNotFoundError(f"Root not found: {args.root}")

    files = sorted(args.root.rglob(args.pattern))
    print(f"Root: {args.root}")
    print(f"Pattern: {args.pattern}")
    print(f"Factor(z): {args.factor}")
    print(f"Matched files: {len(files)}")

    if not files:
        return

    ok_count = 0
    skip_count = 0
    fail_count = 0
    for idx, file_path in enumerate(files, 1):
        status, msg = process_one_file(
            file_path, factor=args.factor, order=args.order, dry_run=args.dry_run, force=args.force
        )
        print(f"[{idx}/{len(files)}] {msg}")
        if status == "ok":
            ok_count += 1
        elif status == "skip":
            skip_count += 1
        else:
            fail_count += 1

    print("-" * 60)
    print(f"Done. success={ok_count}, skipped={skip_count}, failed={fail_count}, dry_run={args.dry_run}")


if __name__ == "__main__":
    main()

