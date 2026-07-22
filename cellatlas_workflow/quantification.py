"""Generic tracking and protein/intensity quantification utilities."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np

from .manifest import DatasetManifest


@dataclass
class CellMeasurement:
    sample_id: str
    timepoint: str
    label: int
    volume_voxels: int
    centroid_z: float
    centroid_y: float
    centroid_x: float
    channel: str = ""
    intensity_mean: Optional[float] = None
    intensity_sum: Optional[float] = None
    intensity_max: Optional[float] = None
    intensity_std: Optional[float] = None
    surface_area_voxels: Optional[int] = None


def _load_volume(path: Path) -> np.ndarray:
    import nibabel as nib

    return np.asanyarray(nib.load(str(path)).dataobj)


def _centroid(mask_coords: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[float, float, float]:
    return tuple(float(axis.mean()) for axis in mask_coords)  # type: ignore[return-value]


def _estimate_surface_area(label_mask: np.ndarray) -> int:
    """Estimate surface area by counting boundary voxels (voxel faces exposed to background)."""
    from scipy.ndimage import binary_erosion

    # Boundary = label region minus its erosion
    inner = binary_erosion(label_mask).astype(np.uint8)
    boundary = label_mask.astype(np.uint8) - inner
    return int(boundary.sum())


def measure_segcell(
    segcell_path: Path,
    sample_id: str,
    timepoint: str,
    intensity_channels: Optional[Dict[str, Path]] = None,
    compute_surface: bool = False,
) -> list[CellMeasurement]:
    """Measure every labeled cell in a SegCell volume.

    Parameters
    ----------
    segcell_path : Path
        Path to integer-labeled cell instance NIfTI.
    sample_id : str
        Sample identifier.
    timepoint : str
        Timepoint label.
    intensity_channels : dict, optional
        Mapping of channel name -> NIfTI path for intensity readout.
    compute_surface : bool
        Whether to estimate cell surface area (slower).

    Returns
    -------
    list of CellMeasurement
    """
    seg = _load_volume(segcell_path).astype(np.int64, copy=False)
    channel_arrays = {
        name: _load_volume(path).astype(np.float32, copy=False)
        for name, path in (intensity_channels or {}).items()
        if path.exists()
    }
    measurements: list[CellMeasurement] = []
    for label in np.unique(seg):
        if int(label) == 0:
            continue
        coords = np.where(seg == label)
        volume = int(len(coords[0]))
        cz, cy, cx = _centroid(coords)
        surface = _estimate_surface_area(seg == label) if compute_surface else None

        if not channel_arrays:
            measurements.append(
                CellMeasurement(
                    sample_id=sample_id,
                    timepoint=timepoint,
                    label=int(label),
                    volume_voxels=volume,
                    centroid_z=cz,
                    centroid_y=cy,
                    centroid_x=cx,
                    surface_area_voxels=surface,
                )
            )
            continue
        for channel_name, image in channel_arrays.items():
            if image.shape != seg.shape:
                continue
            values = image[coords]
            measurements.append(
                CellMeasurement(
                    sample_id=sample_id,
                    timepoint=timepoint,
                    label=int(label),
                    volume_voxels=volume,
                    centroid_z=cz,
                    centroid_y=cy,
                    centroid_x=cx,
                    channel=channel_name,
                    intensity_mean=float(values.mean()) if values.size else 0.0,
                    intensity_sum=float(values.sum()) if values.size else 0.0,
                    intensity_max=float(values.max()) if values.size else 0.0,
                    intensity_std=float(values.std()) if values.size else 0.0,
                    surface_area_voxels=surface,
                )
            )
    return measurements


def quantify_manifest(
    manifest: DatasetManifest,
    output_csv: Path,
    compute_surface: bool = False,
) -> int:
    """Quantify all cell instances in a dataset manifest.

    Returns
    -------
    int
        Number of measurement rows written.
    """
    root = Path(manifest.root)
    rows: list[CellMeasurement] = []
    for sample in manifest.samples:
        for tp in sample.timepoints:
            seg_channel = tp.channels.get("seg_cell")
            if seg_channel is None:
                continue
            protein_channels = {
                name: root / channel.path
                for name, channel in tp.channels.items()
                if channel.role == "protein"
            }
            rows.extend(
                measure_segcell(
                    segcell_path=root / seg_channel.path,
                    sample_id=sample.sample_id,
                    timepoint=tp.timepoint,
                    intensity_channels=protein_channels,
                    compute_surface=compute_surface,
                )
            )
    write_measurements(rows, output_csv)
    return len(rows)


def write_measurements(rows: Iterable[CellMeasurement], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "timepoint",
        "label",
        "volume_voxels",
        "surface_area_voxels",
        "centroid_z",
        "centroid_y",
        "centroid_x",
        "channel",
        "intensity_mean",
        "intensity_sum",
        "intensity_max",
        "intensity_std",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def summarize_quantification(
    manifest: DatasetManifest,
    output_dir: Path,
    group_by: str = "sample_id",
) -> int:
    """Generate per-sample (or per-timepoint) summary statistics.

    Parameters
    ----------
    manifest : DatasetManifest
    output_dir : Path
        Directory where summary CSV and JSON are written.
    group_by : str
        "sample_id" or "timepoint".

    Returns
    -------
    int
        Number of summary rows written.
    """
    from .statistics import summarize_metrics

    root = Path(manifest.root)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect all measurements grouped by the specified key
    groups: dict[str, list[CellMeasurement]] = {}
    for sample in manifest.samples:
        for tp in sample.timepoints:
            seg_channel = tp.channels.get("seg_cell")
            if seg_channel is None:
                continue
            protein_channels = {
                name: root / channel.path
                for name, channel in tp.channels.items()
                if channel.role == "protein"
            }
            measurements = measure_segcell(
                segcell_path=root / seg_channel.path,
                sample_id=sample.sample_id,
                timepoint=tp.timepoint,
                intensity_channels=protein_channels,
            )
            group_key = sample.sample_id if group_by == "sample_id" else f"{sample.sample_id}_{tp.timepoint}"
            groups.setdefault(group_key, []).extend(measurements)

    # Compute summaries per group
    summary_rows: list[dict] = []
    for group_key, items in sorted(groups.items()):
        volumes = [m.volume_voxels for m in items]
        vol_summary = summarize_metrics(volumes)
        row = {
            group_by: group_key,
            "cell_count": len(items),
            "volume_mean": vol_summary["mean"],
            "volume_std": vol_summary["std"],
            "volume_median": vol_summary["median"],
            "total_volume_voxels": sum(volumes),
        }

        # Per-channel intensity summaries
        channels_seen = set(m.channel for m in items if m.channel)
        for ch in sorted(channels_seen):
            ch_measurements = [m for m in items if m.channel == ch]
            ch_intensities = [m.intensity_mean for m in ch_measurements if m.intensity_mean is not None]
            if ch_intensities:
                ch_summary = summarize_metrics(ch_intensities)
                row[f"{ch}_intensity_mean"] = ch_summary["mean"]
                row[f"{ch}_intensity_std"] = ch_summary["std"]
                row[f"{ch}_intensity_cv"] = ch_summary["std"] / ch_summary["mean"] if ch_summary["mean"] != 0 else float("nan")

        summary_rows.append(row)

    # Write CSV
    csv_path = output_dir / f"summary_by_{group_by}.csv"
    if summary_rows:
        fieldnames = list(summary_rows[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)

    # Write JSON summary
    json_path = output_dir / f"summary_by_{group_by}.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2, ensure_ascii=False)

    return len(summary_rows)


def compare_channels(
    manifest: DatasetManifest,
    output_csv: Path,
    channel_a: str,
    channel_b: str,
) -> int:
    """Compare two protein channels across shared cells.

    Writes a CSV with per-cell matched intensity values for
    channel_a and channel_b, enabling correlation analysis.

    Returns
    -------
    int
        Number of matched cell rows.
    """
    root = Path(manifest.root)
    rows: list[dict] = []

    for sample in manifest.samples:
        for tp in sample.timepoints:
            seg_channel = tp.channels.get("seg_cell")
            if seg_channel is None:
                continue
            ch_a_path = (root / tp.channels[channel_a].path) if channel_a in tp.channels else None
            ch_b_path = (root / tp.channels[channel_b].path) if channel_b in tp.channels else None
            if ch_a_path is None or ch_b_path is None:
                continue

            seg = _load_volume(root / seg_channel.path).astype(np.int64, copy=False)
            img_a = _load_volume(ch_a_path).astype(np.float32, copy=False)
            img_b = _load_volume(ch_b_path).astype(np.float32, copy=False)

            if img_a.shape != seg.shape or img_b.shape != seg.shape:
                continue

            for label in np.unique(seg):
                if int(label) == 0:
                    continue
                mask = seg == label
                vals_a = img_a[mask]
                vals_b = img_b[mask]
                rows.append({
                    "sample_id": sample.sample_id,
                    "timepoint": tp.timepoint,
                    "label": int(label),
                    f"{channel_a}_mean": float(vals_a.mean()),
                    f"{channel_b}_mean": float(vals_b.mean()),
                    f"{channel_a}_sum": float(vals_a.sum()),
                    f"{channel_b}_sum": float(vals_b.sum()),
                    "volume_voxels": int(mask.sum()),
                })

    # Write output
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fieldnames = list(rows[0].keys())
        with output_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    return len(rows)


def write_centroid_tracks(manifest: DatasetManifest, output_csv: Path) -> int:
    """Write a simple centroid table that can seed downstream tracking.

    This is intentionally not a full lineage tracker. It creates a stable,
    generic CSV interface that can be consumed by Ultrack/Mastodon adapters or
    simple nearest-neighbor scripts.
    """

    count = quantify_manifest(manifest, output_csv)
    return count
