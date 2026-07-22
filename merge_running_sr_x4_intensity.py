#!/usr/bin/env python3
"""
Voxel-wise merge for RunningDataset and SREmbryos x4.

For each embryo and each tp:
- If both Running and SR files exist:
    merged = w_run * running + w_sr * sr, where w_run + w_sr = 1
- If only one exists:
    use the available one as fallback.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Iterable, Optional

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom


DEFAULT_RUNNING_ROOT = Path("/home/cimda/Documents/zelinli_code/CellAtlas/DataSource/RunningDataset")
DEFAULT_SR_ROOT = Path("/home/cimda/Documents/zelinli_code/CellAtlas/DataSource/SREmbryos")
DEFAULT_OUTPUT_ROOT = Path("/home/cimda/Documents/zelinli_code/CellAtlas/DataSource/MergedRunningSREmbryosX4")


def parse_ratio(text: str) -> tuple[int, int, float, float]:
    parts = text.split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid ratio `{text}`. Use format like `1:3`.")
    run_w = int(parts[0].strip())
    sr_w = int(parts[1].strip())
    if run_w < 0 or sr_w < 0:
        raise ValueError("Ratio values must be non-negative.")
    if run_w == 0 and sr_w == 0:
        raise ValueError("At least one side in ratio must be > 0.")
    total = run_w + sr_w
    return run_w, sr_w, float(run_w) / float(total), float(sr_w) / float(total)


def parse_embryos(text: Optional[str]) -> Optional[set[str]]:
    if not text:
        return None
    names = [x.strip() for x in text.split(",") if x.strip()]
    return set(names) if names else None


def list_embryo_dirs(root: Path) -> list[str]:
    if not root.exists():
        return []
    return sorted([p.name for p in root.iterdir() if p.is_dir()])


def remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def link_or_copy_item(src: Path, dst: Path, mode: str, dry_run: bool) -> str:
    if dst.exists() or dst.is_symlink():
        return "skip_exists"
    if dry_run:
        return "planned"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        os.symlink(src.resolve(), dst)
    else:
        if src.is_dir():
            shutil.copytree(src, dst, symlinks=False)
        else:
            shutil.copy2(src, dst)
    return "written"


def link_or_copy_file(src: Path, dst: Path, mode: str, overwrite: bool, dry_run: bool) -> str:
    if dst.exists() or dst.is_symlink():
        if not overwrite:
            return "skip_exists"
        if not dry_run:
            remove_path(dst)
    if dry_run:
        return "planned"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        os.symlink(src.resolve(), dst)
    else:
        shutil.copy2(src, dst)
    return "written"


def running_membrane_sources(run_embryo_dir: Path, embryo: str) -> list[Path]:
    raw_memb_dir = run_embryo_dir / "RawMemb"
    if not raw_memb_dir.exists():
        return []
    return sorted(raw_memb_dir.glob(f"{embryo}_*_rawMemb.nii.gz"))


def sr_membrane_sources(sr_embryo_dir: Path, embryo: str) -> list[Path]:
    files = sorted(sr_embryo_dir.glob(f"{embryo}_*_rawMemb_sr_x4.nii.gz"))
    if files:
        return files
    raw_memb_dir = sr_embryo_dir / "RawMemb"
    if raw_memb_dir.exists():
        files = sorted(raw_memb_dir.glob(f"{embryo}_*_rawMemb_sr_x4.nii.gz"))
        if files:
            return files
        files = sorted(raw_memb_dir.glob(f"{embryo}_*_rawMemb.nii.gz"))
        if files:
            return files
    return []


def tp_from_name(name: str) -> Optional[str]:
    parts = name.split("_")
    if len(parts) < 2:
        return None
    return parts[1]


def build_tp_map(files: list[Path]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for p in files:
        tp = tp_from_name(p.name)
        if tp is not None and tp not in out:
            out[tp] = p
    return out


def iter_running_aux_children(run_embryo_dir: Path) -> Iterable[Path]:
    if not run_embryo_dir.exists():
        return []
    return [p for p in sorted(run_embryo_dir.iterdir()) if p.name != "RawMemb"]


def iter_sr_aux_children(sr_embryo_dir: Path) -> Iterable[Path]:
    if not sr_embryo_dir.exists():
        return []
    out = []
    for p in sorted(sr_embryo_dir.iterdir()):
        if p.name == "RawMemb":
            continue
        if p.is_file() and p.name.endswith("_rawMemb_sr_x4.nii.gz"):
            continue
        out.append(p)
    return out


def cast_like(dtype: np.dtype, arr: np.ndarray) -> np.ndarray:
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        arr = np.rint(arr)
        arr = np.clip(arr, info.min, info.max)
    return arr.astype(dtype, copy=False)


def resize_to_shape(arr: np.ndarray, target_shape: tuple[int, ...], order: int = 1) -> np.ndarray:
    if tuple(arr.shape) == tuple(target_shape):
        return arr
    factors = [float(t) / float(s) for s, t in zip(arr.shape, target_shape)]
    resized = zoom(arr, zoom=factors, order=order, mode="nearest", prefilter=(order > 1))

    # Guard for one-voxel rounding differences.
    if tuple(resized.shape) != tuple(target_shape):
        fixed = np.zeros(target_shape, dtype=resized.dtype)
        common = tuple(slice(0, min(a, b)) for a, b in zip(resized.shape, target_shape))
        fixed[common] = resized[common]
        resized = fixed
    return resized


def load_nifti(path: Path, load_data: bool) -> tuple[Optional[nib.Nifti1Image], Optional[np.ndarray], Optional[str]]:
    try:
        img = nib.load(str(path))
        if not load_data:
            return img, None, None
        arr = np.asanyarray(img.dataobj)
        return img, arr, None
    except Exception as exc:
        return None, None, str(exc)


def write_nifti(dst: Path, arr: np.ndarray, ref_img: nib.Nifti1Image, overwrite: bool, dry_run: bool) -> str:
    if dst.exists() or dst.is_symlink():
        if not overwrite:
            return "skip_exists"
        if not dry_run:
            remove_path(dst)
    if dry_run:
        return "planned"
    dst.parent.mkdir(parents=True, exist_ok=True)
    header = ref_img.header.copy()
    header.set_data_dtype(arr.dtype)
    out = nib.Nifti1Image(arr, affine=ref_img.affine, header=header)
    nib.save(out, str(dst))
    return "written"


def main() -> None:
    parser = argparse.ArgumentParser(description="Voxel-wise intensity merge: RunningDataset + SREmbryos x4.")
    parser.add_argument("--running-root", type=Path, default=DEFAULT_RUNNING_ROOT)
    parser.add_argument("--sr-root", type=Path, default=DEFAULT_SR_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--mode", choices=["symlink", "copy"], default="symlink")
    parser.add_argument("--embryos", type=str, default=None)
    parser.add_argument("--rawmemb-ratio", type=str, default="1:1", help="Running:SR ratio, e.g. 1:3 or 3:1")
    parser.add_argument("--output-dtype", choices=["keep", "float32"], default="keep")
    parser.add_argument(
        "--on-shape-mismatch",
        choices=["resize", "skip", "error"],
        default="resize",
        help="When shapes differ and both files exist: resize larger to smaller, or skip, or error.",
    )
    parser.add_argument("--overwrite-existing", action="store_true")
    parser.add_argument("--clear-output", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_w, sr_w, w_run, w_sr = parse_ratio(args.rawmemb_ratio)

    if not args.running_root.exists():
        raise FileNotFoundError(f"Running root not found: {args.running_root}")
    if not args.sr_root.exists():
        raise FileNotFoundError(f"SR root not found: {args.sr_root}")

    if args.clear_output and args.output_root.exists():
        if args.dry_run:
            print(f"[DRY-RUN] would clear output root: {args.output_root}")
        else:
            shutil.rmtree(args.output_root)

    args.output_root.mkdir(parents=True, exist_ok=True)

    requested = parse_embryos(args.embryos)
    running_embryos = set(list_embryo_dirs(args.running_root))
    sr_embryos = set(list_embryo_dirs(args.sr_root))
    embryos = sorted((running_embryos | sr_embryos) if requested is None else requested)

    print(f"Running root: {args.running_root}")
    print(f"SR root: {args.sr_root}")
    print(f"Output root: {args.output_root}")
    print(f"Blend ratio (Running:SR) = {run_w}:{sr_w}")
    print(f"Blend weights (Running, SR) = ({w_run:.6f}, {w_sr:.6f})")
    print(f"Embryo count: {len(embryos)}")

    raw_written = 0
    raw_skipped = 0
    raw_failed = 0
    tp_both = 0
    tp_merged = 0
    tp_run_only = 0
    tp_sr_only = 0
    tp_resized = 0

    for embryo in embryos:
        run_emb = args.running_root / embryo
        sr_emb = args.sr_root / embryo
        out_emb = args.output_root / embryo
        out_emb.mkdir(parents=True, exist_ok=True)

        for child in iter_running_aux_children(run_emb):
            link_or_copy_item(child, out_emb / child.name, mode=args.mode, dry_run=args.dry_run)
        for child in iter_sr_aux_children(sr_emb):
            link_or_copy_item(child, out_emb / child.name, mode=args.mode, dry_run=args.dry_run)

        out_raw = out_emb / "RawMemb"
        out_raw.mkdir(parents=True, exist_ok=True)

        run_map = build_tp_map(running_membrane_sources(run_emb, embryo))
        sr_map = build_tp_map(sr_membrane_sources(sr_emb, embryo))
        all_tps = sorted(set(run_map.keys()) | set(sr_map.keys()))

        for tp in all_tps:
            run_src = run_map.get(tp)
            sr_src = sr_map.get(tp)
            dst = out_raw / f"{embryo}_{tp}_rawMemb.nii.gz"

            if run_src is not None and sr_src is not None:
                tp_both += 1
                run_img, run_arr, run_err = load_nifti(run_src, load_data=not args.dry_run)
                sr_img, sr_arr, sr_err = load_nifti(sr_src, load_data=not args.dry_run)
                if run_img is None or sr_img is None:
                    raw_failed += 1
                    print(f"ERROR {embryo}_{tp}: running_err={run_err}, sr_err={sr_err}")
                    continue
                run_shape = tuple(run_img.shape)
                sr_shape = tuple(sr_img.shape)
                shape_mismatch = run_shape != sr_shape
                if shape_mismatch:
                    if args.on_shape_mismatch == "error":
                        raise ValueError(f"{embryo}_{tp}: shape mismatch {run_shape} vs {sr_shape}")
                    if args.on_shape_mismatch == "skip":
                        raw_skipped += 1
                        print(f"SKIP {embryo}_{tp}: shape mismatch {run_shape} vs {sr_shape}")
                        continue

                    # resize mode: downsample larger volume to smaller one
                    run_voxels = int(np.prod(run_shape))
                    sr_voxels = int(np.prod(sr_shape))
                    if run_voxels <= sr_voxels:
                        target_shape = run_shape
                        resize_target = "sr->running"
                    else:
                        target_shape = sr_shape
                        resize_target = "running->sr"
                    print(
                        f"RESIZE {embryo}_{tp}: {run_shape} vs {sr_shape}, "
                        f"using target {target_shape} ({resize_target})"
                    )
                    tp_resized += 1
                else:
                    target_shape = run_shape

                if args.dry_run:
                    status = write_nifti(
                        dst=dst,
                        arr=np.zeros(target_shape, dtype=np.float32),
                        ref_img=run_img if tuple(run_img.shape) == target_shape else sr_img,
                        overwrite=args.overwrite_existing,
                        dry_run=True,
                    )
                else:
                    if run_arr is None or sr_arr is None:
                        raw_failed += 1
                        print(f"ERROR {embryo}_{tp}: failed to read voxel data")
                        continue
                    run_arr_f = run_arr.astype(np.float32, copy=False)
                    sr_arr_f = sr_arr.astype(np.float32, copy=False)
                    if tuple(run_arr_f.shape) != target_shape:
                        run_arr_f = resize_to_shape(run_arr_f, target_shape, order=1)
                    if tuple(sr_arr_f.shape) != target_shape:
                        sr_arr_f = resize_to_shape(sr_arr_f, target_shape, order=1)

                    merged = w_run * run_arr_f + w_sr * sr_arr_f
                    if args.output_dtype == "keep":
                        merged = cast_like(run_arr.dtype, merged)
                    else:
                        merged = merged.astype(np.float32, copy=False)
                    status = write_nifti(
                        dst=dst,
                        arr=merged,
                        ref_img=run_img if tuple(run_img.shape) == target_shape else sr_img,
                        overwrite=args.overwrite_existing,
                        dry_run=False,
                    )

                if status in ("written", "planned"):
                    raw_written += 1
                    tp_merged += 1
                else:
                    raw_skipped += 1

            elif run_src is not None:
                tp_run_only += 1
                status = link_or_copy_file(
                    src=run_src, dst=dst, mode=args.mode, overwrite=args.overwrite_existing, dry_run=args.dry_run
                )
                if status in ("written", "planned"):
                    raw_written += 1
                else:
                    raw_skipped += 1

            elif sr_src is not None:
                tp_sr_only += 1
                status = link_or_copy_file(
                    src=sr_src, dst=dst, mode=args.mode, overwrite=args.overwrite_existing, dry_run=args.dry_run
                )
                if status in ("written", "planned"):
                    raw_written += 1
                else:
                    raw_skipped += 1

    print("-" * 70)
    print(f"RawMemb written/planned: {raw_written}")
    print(f"RawMemb skipped: {raw_skipped}")
    print(f"RawMemb failed: {raw_failed}")
    print(f"Overlapping tps: {tp_both}")
    print(f"Merged overlapping tps: {tp_merged}")
    print(f"Resized overlapping tps: {tp_resized}")
    print(f"Running-only tps: {tp_run_only}")
    print(f"SR-only tps: {tp_sr_only}")
    print(f"Dry run: {args.dry_run}")


if __name__ == "__main__":
    main()

