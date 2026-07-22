#!/usr/bin/env python
"""Generic cell quantification script — no C. elegans dependencies.

Works with any SegCell instance segmentation output and optional protein channels.
Does NOT require:
  - name_dictionary_TUNETr.csv
  - CellFate.xls
  - CD lineage files
  - AnnotatedNuc

Usage:
    # Basic quantification from a dataset manifest
    python generic_quantification.py \\
        --manifest dataset_manifest.json \\
        --out-dir ./quantification_output

    # Direct quantification of a single SegCell volume
    python generic_quantification.py \\
        --segcell-dir ./output/embryo1/SegCell \\
        --out-dir ./quantification_output \\
        --sample-id embryo1 \\
        --protein-dirs ./raw/HMR1:./HMR1_channel
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

# Add repo root to path
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cellatlas_workflow.manifest import DatasetManifest
from cellatlas_workflow.quantification import (
    CellMeasurement,
    _load_volume,
    _centroid,
    _estimate_surface_area,
    measure_segcell,
    write_measurements,
)
from cellatlas_workflow.statistics import summarize_metrics, bootstrap_ci


def scan_segcell_directory(
    segcell_dir: Path,
    pattern: str = "*_segCell.nii.gz",
) -> dict[str, Path]:
    """Scan a directory of SegCell files and map timepoint -> path."""
    files = sorted(segcell_dir.glob(pattern))
    if not files:
        files = sorted(segcell_dir.glob("*.nii.gz"))
    if not files:
        files = sorted(segcell_dir.glob("*.tif")) + sorted(segcell_dir.glob("*.tiff"))

    tp_map: dict[str, Path] = {}
    for fp in files:
        # Extract timepoint from filename
        parts = fp.stem.replace(".nii", "").split("_")
        tp = "000"
        for part in parts:
            if part.isdigit():
                tp = part.zfill(3)
                break
        # Ensure unique keys
        key = tp
        while key in tp_map:
            key = key + "b"
        tp_map[key] = fp
    return tp_map


def quantify_from_manifest(
    manifest: DatasetManifest,
    output_dir: Path,
    compute_surface: bool = False,
) -> int:
    """Run quantification using a DatasetManifest.

    Returns total number of cell measurement rows.
    """
    from cellatlas_workflow.quantification import quantify_manifest, summarize_quantification

    output_dir.mkdir(parents=True, exist_ok=True)

    # Full per-cell measurements
    detail_csv = output_dir / "cell_measurements.csv"
    count = quantify_manifest(manifest, detail_csv, compute_surface=compute_surface)
    print(f"Cell measurements: {detail_csv} ({count} rows)")

    # Summary statistics
    summary_dir = output_dir / "summaries"
    n_sample_summary = summarize_quantification(manifest, summary_dir, group_by="sample_id")
    print(f"Per-sample summaries: {summary_dir} ({n_sample_summary} groups)")

    n_tp_summary = summarize_quantification(manifest, summary_dir, group_by="timepoint")
    print(f"Per-timepoint summaries: {summary_dir} ({n_tp_summary} groups)")

    return count


def quantify_from_directory(
    segcell_dir: Path,
    output_dir: Path,
    sample_id: str = "sample",
    protein_dirs: Optional[dict[str, Path]] = None,
    compute_surface: bool = False,
) -> int:
    """Run quantification directly from SegCell and protein directories.

    Returns total number of cell measurement rows.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    tp_map = scan_segcell_directory(segcell_dir)

    # Build protein channel map per timepoint
    protein_maps: dict[str, dict[str, Path]] = defaultdict(dict)
    if protein_dirs:
        for ch_name, ch_dir in protein_dirs.items():
            ch_files = sorted(ch_dir.glob("*.nii.gz")) + sorted(ch_dir.glob("*.tif"))
            for fp in ch_files:
                parts = fp.stem.replace(".nii", "").split("_")
                tp = "000"
                for part in parts:
                    if part.isdigit():
                        tp = part.zfill(3)
                        break
                # Use the timepoint from SegCell if available, else from filename
                for seg_tp in tp_map:
                    if tp == seg_tp or tp in seg_tp:
                        protein_maps[seg_tp][ch_name] = fp
                        break
                else:
                    protein_maps[tp][ch_name] = fp

    all_measurements: list[CellMeasurement] = []
    for tp, seg_path in sorted(tp_map.items()):
        intensity_channels = protein_maps.get(tp, {})
        measurements = measure_segcell(
            segcell_path=seg_path,
            sample_id=sample_id,
            timepoint=tp,
            intensity_channels=intensity_channels,
            compute_surface=compute_surface,
        )
        all_measurements.extend(measurements)
        print(f"  {tp}: {len(measurements)} cells")

    # Write detail CSV
    detail_csv = output_dir / "cell_measurements.csv"
    write_measurements(all_measurements, detail_csv)
    print(f"\nWrote: {detail_csv} ({len(all_measurements)} rows)")

    # Generate summary
    _write_directory_summary(all_measurements, output_dir, sample_id)

    return len(all_measurements)


def _write_directory_summary(
    measurements: list[CellMeasurement],
    output_dir: Path,
    sample_id: str,
) -> None:
    """Write summary statistics for a directory-based quantification."""
    volumes = [m.volume_voxels for m in measurements]

    summary = {
        "sample_id": sample_id,
        "total_cells_measured": len(measurements),
        "unique_cells": len(set(m.label for m in measurements)),
        "volume_stats": summarize_metrics(volumes),
    }

    # Per-channel intensity summaries
    channels = set(m.channel for m in measurements if m.channel)
    for ch in sorted(channels):
        ch_vals = [m.intensity_mean for m in measurements
                   if m.channel == ch and m.intensity_mean is not None]
        if ch_vals:
            summary[f"{ch}_intensity"] = summarize_metrics(ch_vals)

    # Time-series stats
    tp_groups = defaultdict(list)
    for m in measurements:
        tp_groups[m.timepoint].append(m.volume_voxels)

    timepoint_summaries = {}
    for tp, vols in sorted(tp_groups.items()):
        timepoint_summaries[tp] = {
            "cell_count": len(vols),
            "total_volume": int(sum(vols)),
            "mean_volume": float(np.mean(vols)),
        }

    summary["timepoints"] = timepoint_summaries

    json_path = output_dir / "summary.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Summary: {json_path}")

    # Time-series CSV
    ts_csv = output_dir / "timepoint_summary.csv"
    with ts_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["timepoint", "cell_count", "total_volume", "mean_volume"])
        writer.writeheader()
        for tp, stats in sorted(timepoint_summaries.items()):
            writer.writerow({"timepoint": tp, **stats})
    print(f"Timepoint summary: {ts_csv}")


def main():
    parser = argparse.ArgumentParser(
        description="Generic cell quantification (no C. elegans dependencies)."
    )

    # Mode selection
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--manifest", type=Path, help="Dataset manifest JSON path.")
    mode.add_argument("--segcell-dir", type=Path, help="Directory containing *_segCell.nii.gz files.")

    # Common options
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    parser.add_argument("--sample-id", type=str, default="sample", help="Sample ID (for --segcell-dir mode).")
    parser.add_argument("--compute-surface", action="store_true", help="Estimate cell surface area (slower).")

    # Protein channels (for --segcell-dir mode)
    parser.add_argument(
        "--protein-dirs", type=str, default=None,
        help="Colon-separated protein channel specs: name1:path1,name2:path2",
    )

    args = parser.parse_args()

    # Parse protein dirs
    protein_dirs: Optional[dict[str, Path]] = None
    if args.protein_dirs:
        protein_dirs = {}
        for spec in args.protein_dirs.split(","):
            name, path_str = spec.split(":", 1)
            protein_dirs[name.strip()] = Path(path_str.strip())

    if args.manifest:
        manifest = DatasetManifest.load_json(args.manifest)
        count = quantify_from_manifest(
            manifest, args.out_dir, compute_surface=args.compute_surface
        )
    else:
        count = quantify_from_directory(
            segcell_dir=args.segcell_dir,
            output_dir=args.out_dir,
            sample_id=args.sample_id,
            protein_dirs=protein_dirs,
            compute_surface=args.compute_surface,
        )

    print(f"\nDone: {count} total cell measurements")


if __name__ == "__main__":
    main()
