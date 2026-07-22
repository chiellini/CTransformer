#!/usr/bin/env python
"""Run vendored Cellpose3D as an optional adaptive source for CellAtlas."""

import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml
from scipy import ndimage


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CFG = "para_config/3_Cellpose3D_adaptive_backup_running_new6.yaml"


def _load_yaml(path):
    with open(path, "r") as handle:
        return yaml.safe_load(handle) or {}


def _resolve_path(value):
    if value is None:
        return None
    path = Path(os.fspath(value))
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item) for item in value]


def _as_tuple(value, default):
    if value is None:
        value = default
    return tuple(str(int(item)) for item in value)


def _str_to_bool(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def _timepoint_from_raw(path):
    stem = path.name.replace("_rawMemb.nii.gz", "")
    parts = stem.split("_")
    if len(parts) < 2 or not parts[1].isdigit():
        raise ValueError("Cannot parse timepoint from {}".format(path))
    return int(parts[1])


def _sample_id_from_raw(path):
    return path.name.replace("_rawMemb.nii.gz", "")


def _in_range(timepoint, timepoint_min, timepoint_max):
    if timepoint_min is not None and int(timepoint) < int(timepoint_min):
        return False
    if timepoint_max is not None and int(timepoint) > int(timepoint_max):
        return False
    return True


def _boundary_from_labels(labels):
    labels = np.asarray(labels)
    boundary = np.zeros(labels.shape, dtype=bool)
    for axis in range(labels.ndim):
        diff = np.diff(labels, axis=axis) != 0
        before = [slice(None)] * labels.ndim
        after = [slice(None)] * labels.ndim
        before[axis] = slice(0, -1)
        after[axis] = slice(1, None)
        boundary[tuple(before)] |= diff
        boundary[tuple(after)] |= diff
    return boundary


def _save_like(path, data, reference_img, dtype):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = nib.Nifti1Image(data.astype(dtype, copy=False), reference_img.affine, reference_img.header)
    nib.save(out, str(path))


def _export_standard_outputs(embryo_name, raw_dir, out_dir, cfg):
    seg_cell_dir = out_dir / embryo_name / "SegCell"
    seg_memb_dir = out_dir / embryo_name / "SegMemb"
    source_seg_dir = out_dir / embryo_name / "SegCell"
    pattern = cfg.get("raw_pattern", "*_rawMemb.nii.gz")
    tp_min = cfg.get("run_timepoint_min")
    tp_max = cfg.get("run_timepoint_max")
    dilation = int(cfg.get("pseudo_segmemb_dilation", 1))
    membrane_value = int(cfg.get("pseudo_segmemb_value", 256))
    skip_existing = _str_to_bool(cfg.get("skip_existing_standard_outputs", True))

    exported = []
    for raw_file in sorted(raw_dir.glob(pattern)):
        timepoint = _timepoint_from_raw(raw_file)
        if not _in_range(timepoint, tp_min, tp_max):
            continue
        sample_id = _sample_id_from_raw(raw_file)
        source_cell = source_seg_dir / "{}_segCell_cellpose3d.nii.gz".format(sample_id)
        standard_cell = seg_cell_dir / "{}_segCell.nii.gz".format(sample_id)
        standard_memb = seg_memb_dir / "{}_segMemb.nii.gz".format(sample_id)
        if not source_cell.exists():
            print("Missing Cellpose3D output, skip export: {}".format(source_cell), flush=True)
            continue
        if standard_cell.exists() and standard_memb.exists() and skip_existing:
            exported.append((standard_cell, standard_memb, "skipped_existing"))
            continue

        if source_cell != standard_cell:
            standard_cell.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(str(source_cell), str(standard_cell))

        cell_img = nib.load(str(standard_cell))
        labels = np.asanyarray(cell_img.dataobj)
        boundary = _boundary_from_labels(labels)
        if dilation > 0:
            boundary = ndimage.binary_dilation(boundary, iterations=dilation)
        pseudo_memb = boundary.astype(np.int16, copy=False) * membrane_value
        _save_like(standard_memb, pseudo_memb, cell_img, np.int16)
        exported.append((standard_cell, standard_memb, "exported"))
    return exported


def _write_manifest(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _device_from_gpu(gpu_arg, cfg):
    device = cfg.get("device")
    if device:
        return str(device)
    gpu_arg = str(gpu_arg or "").strip()
    if gpu_arg.lower() in ("", "cpu", "-1", "none"):
        return "cpu"
    first_gpu = gpu_arg.strip("[]").split(",")[0].strip()
    return "cuda:{}".format(first_gpu)


def _run_cellpose_for_embryo(embryo_name, cfg, gpu_arg):
    cellpose_root = _resolve_path(cfg.get("cellpose3d_root", "adaptive_methods/cellpose3d"))
    script = cellpose_root / "scripts" / "segment_cellatlas_series_full_cellpose.py"
    checkpoint = _resolve_path(cfg.get("checkpoint", cellpose_root / "epoch=999.ckpt"))
    run_data_path = _resolve_path(cfg["run_data_path"])
    output_root = _resolve_path(cfg["output_data_path"])
    raw_dir = run_data_path / embryo_name / "RawMemb"
    out_dir = output_root / embryo_name

    command = [
        cfg.get("python_bin", sys.executable),
        str(script),
        "--raw-dir",
        str(raw_dir),
        "--pattern",
        str(cfg.get("raw_pattern", "*_rawMemb.nii.gz")),
        "--checkpoint",
        str(checkpoint),
        "--out-dir",
        str(out_dir),
        "--patch-size",
        *_as_tuple(cfg.get("patch_size"), (64, 128, 128)),
        "--stride",
        *_as_tuple(cfg.get("stride"), (48, 96, 96)),
        "--fg-thresh",
        str(cfg.get("fg_thresh", 0.5)),
        "--flow-thresh",
        str(cfg.get("flow_thresh", 0.8)),
        "--fg-overlap-thresh",
        str(cfg.get("fg_overlap_thresh", 0.5)),
        "--convexity-thresh",
        str(cfg.get("convexity_thresh", 0.1)),
        "--min-diam",
        str(cfg.get("min_diam", 5)),
        "--max-diam",
        str(cfg.get("max_diam", 100)),
        "--niter",
        str(cfg.get("niter", 100)),
        "--smoothing-var",
        str(cfg.get("smoothing_var", 1)),
        "--step-size",
        str(cfg.get("step_size", 1)),
        "--device",
        _device_from_gpu(gpu_arg, cfg),
    ]
    if _str_to_bool(cfg.get("skip_existing", True)):
        command.append("--skip-existing")
    if _str_to_bool(cfg.get("no_cache_maps", False)):
        command.append("--no-cache-maps")
    if cfg.get("run_timepoint_min") is not None:
        command.extend(["--timepoint-min", str(cfg.get("run_timepoint_min"))])
    if cfg.get("run_timepoint_max") is not None:
        command.extend(["--timepoint-max", str(cfg.get("run_timepoint_max"))])

    print("Running Cellpose3D:", " ".join(command), flush=True)
    completed = subprocess.run(command, cwd=str(REPO_ROOT), check=False)
    if completed.returncode != 0:
        raise RuntimeError("Cellpose3D failed for {} with return code {}".format(
            embryo_name, completed.returncode
        ))

    exported = _export_standard_outputs(embryo_name, raw_dir, output_root, cfg)
    return [
        {
            "embryo": embryo_name,
            "seg_cell": str(seg_cell),
            "seg_memb": str(seg_memb),
            "status": status,
        }
        for seg_cell, seg_memb, status in exported
    ]


def parse_args():
    parser = argparse.ArgumentParser(description="Run Cellpose3D backup adaptive source.")
    parser.add_argument("-cfg", "--cfg", default=DEFAULT_CFG)
    parser.add_argument("-gpu", "--gpu", default="0")
    parser.add_argument("--output_data_path", default=None)
    parser.add_argument("--run_data_path", default=None)
    parser.add_argument("--embryo_names", default=None)
    parser.add_argument("--run_timepoint_min", default=None)
    parser.add_argument("--run_timepoint_max", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg_path = _resolve_path(args.cfg)
    cfg = _load_yaml(cfg_path)
    if args.output_data_path:
        cfg["output_data_path"] = args.output_data_path
    if args.run_data_path:
        cfg["run_data_path"] = args.run_data_path
    if args.embryo_names:
        cfg["running_embryo_names"] = args.embryo_names
    if args.run_timepoint_min is not None:
        cfg["run_timepoint_min"] = args.run_timepoint_min
    if args.run_timepoint_max is not None:
        cfg["run_timepoint_max"] = args.run_timepoint_max

    output_root = _resolve_path(cfg["output_data_path"])
    rows = []
    for embryo_name in _as_list(cfg.get("running_embryo_names")):
        rows.extend(_run_cellpose_for_embryo(embryo_name, cfg, args.gpu))

    manifest_path = output_root / "cellpose3d_adaptive_manifest.csv"
    _write_manifest(manifest_path, rows)
    print("Cellpose3D adaptive export complete:", manifest_path, flush=True)


if __name__ == "__main__":
    main()
