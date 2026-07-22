#!/usr/bin/env python
"""Convert tracked CD records into per-timepoint SegNuc marker volumes.

AceTree-style CD files use a coordinate convention that differs from the
NIfTI arrays used by this repository:

* CD ``x`` maps to NIfTI axis 1;
* CD ``y`` maps to NIfTI axis 0; and
* CD ``z`` maps to reversed NIfTI axis 2.

The target shape and spatial metadata are read from a matching reference NIfTI
for every timepoint.  The result is a sparse, identity-labelled SegNuc volume:
one voxel per tracked nucleus.  It is intended as a seed/identity map, not as
a nucleus-shape segmentation.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import nibabel as nib
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Marker:
    """One tracked nucleus projected into a reference NIfTI volume."""

    timepoint: int
    cell: str
    label: int
    cd_x: float
    cd_y: float
    cd_z: float
    voxel_i: int
    voxel_j: int
    voxel_k: int


@dataclass(frozen=True)
class FramePlan:
    """Validated conversion inputs for a single timepoint."""

    timepoint: int
    reference_path: Path
    output_path: Path
    shape: tuple[int, int, int]
    markers: tuple[Marker, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a tracked CD CSV into labelled SegNuc NIfTI volumes."
    )
    parser.add_argument("--embryo", required=True, help="Embryo name used in NIfTI filenames.")
    parser.add_argument("--cd-file", type=Path, required=True, help="AceTree-style CD CSV file.")
    parser.add_argument(
        "--reference-dir",
        type=Path,
        required=True,
        help="Directory containing one reference NIfTI per timepoint, normally RawNuc.",
    )
    parser.add_argument(
        "--reference-suffix",
        default="_rawNuc.nii.gz",
        help="Filename suffix after '<embryo>_<timepoint>'; default: _rawNuc.nii.gz.",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination SegNuc directory.")
    parser.add_argument(
        "--name-dictionary",
        type=Path,
        required=True,
        help="CSV mapping integer labels to cell names.",
    )
    parser.add_argument(
        "--extended-dictionary-out",
        type=Path,
        default=None,
        help="Where to write an embryo-specific extension of the name dictionary.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=None,
        help="Directory for CSV/JSON quality-control reports.",
    )
    parser.add_argument(
        "--source-shape",
        nargs=3,
        type=float,
        metavar=("Y", "X", "Z"),
        default=(512.0, 712.0, 92.0),
        help=(
            "CD coordinate-system dimensions in Y, X, Z order. "
            "The default matches the legacy C. elegans conversion."
        ),
    )
    parser.add_argument(
        "--timepoints",
        nargs="+",
        type=int,
        default=None,
        help="Optional subset of integer timepoints, useful for a smoke test.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing SegNuc files in the output directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate every selected frame without writing any files.",
    )
    return parser.parse_args()


def load_tracking(cd_file: Path) -> pd.DataFrame:
    if not cd_file.is_file():
        raise FileNotFoundError(f"CD file does not exist: {cd_file}")

    tracking = pd.read_csv(cd_file)
    required_columns = {"cell", "time", "x", "y", "z"}
    missing_columns = sorted(required_columns - set(tracking.columns))
    if missing_columns:
        raise ValueError(f"CD file is missing required columns: {', '.join(missing_columns)}")

    tracking = tracking.loc[:, ["cell", "time", "x", "y", "z"]].copy()
    tracking["cell"] = tracking["cell"].astype(str).str.strip()
    tracking["time"] = pd.to_numeric(tracking["time"], errors="raise").astype(int)
    for column in ("x", "y", "z"):
        tracking[column] = pd.to_numeric(tracking[column], errors="raise").astype(float)

    if (tracking["time"] < 1).any():
        raise ValueError("CD timepoints must be positive integers.")
    if (tracking["cell"] == "").any():
        raise ValueError("CD file contains an empty cell name.")
    if tracking.duplicated(["time", "cell"]).any():
        examples = tracking.loc[tracking.duplicated(["time", "cell"], keep=False), ["time", "cell"]]
        raise ValueError(f"CD file contains duplicate cell/time records: {examples.head().to_dict('records')}")
    return tracking.sort_values(["time", "cell"], kind="stable").reset_index(drop=True)


def load_name_dictionary(path: Path) -> dict[str, int]:
    if not path.is_file():
        raise FileNotFoundError(f"Name dictionary does not exist: {path}")

    dataframe = pd.read_csv(path, index_col=0)
    if dataframe.empty or dataframe.shape[1] == 0:
        raise ValueError(f"Name dictionary has no label-to-cell mapping: {path}")

    name_to_label: dict[str, int] = {}
    for raw_label, raw_name in dataframe.iloc[:, 0].items():
        if pd.isna(raw_name):
            continue
        label = int(raw_label)
        name = str(raw_name).strip()
        if not name:
            continue
        if name in name_to_label:
            raise ValueError(f"Name dictionary has duplicate cell name: {name}")
        name_to_label[name] = label
    if not name_to_label:
        raise ValueError(f"Name dictionary has no usable mappings: {path}")
    return name_to_label


def extend_name_dictionary(
    name_to_label: dict[str, int], tracked_cells: Iterable[str]
) -> tuple[dict[str, int], list[str]]:
    extended = dict(name_to_label)
    missing_cells = sorted(set(tracked_cells) - set(extended))
    next_label = max(extended.values()) + 1
    for cell in missing_cells:
        extended[cell] = next_label
        next_label += 1
    return extended, missing_cells


def reference_path_for_timepoint(args: argparse.Namespace, timepoint: int) -> Path:
    return args.reference_dir / f"{args.embryo}_{timepoint:03d}{args.reference_suffix}"


def output_path_for_timepoint(args: argparse.Namespace, timepoint: int) -> Path:
    return args.output_dir / f"{args.embryo}_{timepoint:03d}_segNuc.nii.gz"


def project_cd_coordinate(
    cd_x: float,
    cd_y: float,
    cd_z: float,
    target_shape: tuple[int, int, int],
    source_shape: tuple[float, float, float],
) -> tuple[int, int, int]:
    """Project one CD point using the repository's legacy axis convention."""
    source_y, source_x, source_z = source_shape
    target_i, target_j, target_k = target_shape
    voxel_i = int(np.floor(cd_y * target_i / source_y))
    voxel_j = int(np.floor(cd_x * target_j / source_x))
    voxel_k = target_k - int(np.floor(cd_z * target_k / source_z))
    return voxel_i, voxel_j, voxel_k


def validate_coordinate(
    coordinate: tuple[int, int, int], target_shape: tuple[int, int, int], marker: tuple[int, str]
) -> None:
    if any(index < 0 or index >= limit for index, limit in zip(coordinate, target_shape)):
        timepoint, cell = marker
        raise ValueError(
            f"Projected CD coordinate is outside the NIfTI volume for {cell} at t={timepoint:03d}: "
            f"voxel={coordinate}, shape={target_shape}"
        )


def build_frame_plans(
    tracking: pd.DataFrame,
    name_to_label: dict[str, int],
    args: argparse.Namespace,
) -> list[FramePlan]:
    selected_timepoints = set(args.timepoints) if args.timepoints else None
    plans: list[FramePlan] = []
    source_shape = tuple(float(value) for value in args.source_shape)

    for timepoint, frame_tracking in tracking.groupby("time", sort=True):
        timepoint = int(timepoint)
        if selected_timepoints is not None and timepoint not in selected_timepoints:
            continue

        reference_path = reference_path_for_timepoint(args, timepoint)
        if not reference_path.is_file():
            raise FileNotFoundError(f"Missing reference NIfTI for t={timepoint:03d}: {reference_path}")
        reference = nib.load(str(reference_path))
        if len(reference.shape) != 3:
            raise ValueError(f"Reference NIfTI must be 3D: {reference_path} has shape {reference.shape}")
        target_shape = tuple(int(value) for value in reference.shape)

        output_path = output_path_for_timepoint(args, timepoint)
        if output_path.exists() and not args.overwrite and not args.dry_run:
            raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")

        seen_coordinates: dict[tuple[int, int, int], str] = {}
        markers: list[Marker] = []
        for row in frame_tracking.itertuples(index=False):
            coordinate = project_cd_coordinate(row.x, row.y, row.z, target_shape, source_shape)
            validate_coordinate(coordinate, target_shape, (timepoint, row.cell))
            if coordinate in seen_coordinates:
                first_cell = seen_coordinates[coordinate]
                raise ValueError(
                    f"Two tracked nuclei project to one voxel at t={timepoint:03d}, voxel={coordinate}: "
                    f"{first_cell} and {row.cell}."
                )
            seen_coordinates[coordinate] = row.cell
            markers.append(
                Marker(
                    timepoint=timepoint,
                    cell=row.cell,
                    label=name_to_label[row.cell],
                    cd_x=float(row.x),
                    cd_y=float(row.y),
                    cd_z=float(row.z),
                    voxel_i=coordinate[0],
                    voxel_j=coordinate[1],
                    voxel_k=coordinate[2],
                )
            )
        plans.append(
            FramePlan(
                timepoint=timepoint,
                reference_path=reference_path,
                output_path=output_path,
                shape=target_shape,
                markers=tuple(markers),
            )
        )

    if selected_timepoints is not None:
        available_timepoints = {plan.timepoint for plan in plans}
        missing_timepoints = sorted(selected_timepoints - available_timepoints)
        if missing_timepoints:
            raise ValueError(f"Requested timepoints absent from the CD file: {missing_timepoints}")
    if not plans:
        raise ValueError("No CD records were selected for conversion.")
    return plans


def write_segnuc(plan: FramePlan) -> None:
    labels = np.zeros(plan.shape, dtype=np.uint16)
    for marker in plan.markers:
        labels[marker.voxel_i, marker.voxel_j, marker.voxel_k] = marker.label

    reference = nib.load(str(plan.reference_path))
    header = reference.header.copy()
    header.set_data_dtype(np.uint16)
    header.set_slope_inter(None, None)
    output_image = nib.Nifti1Image(labels, reference.affine, header=header)

    plan.output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = plan.output_path.with_name(
        f".{plan.output_path.name.removesuffix('.nii.gz')}.tmp.nii.gz"
    )
    nib.save(output_image, str(temporary_path))
    temporary_path.replace(plan.output_path)


def write_reports(
    plans: list[FramePlan],
    args: argparse.Namespace,
    name_to_label: dict[str, int],
    added_cells: list[str],
) -> None:
    report_dir = args.report_dir or args.output_dir.parent / "SegNucReports"
    report_dir.mkdir(parents=True, exist_ok=True)

    markers = [marker for plan in plans for marker in plan.markers]
    marker_rows = [
        {
            "timepoint": marker.timepoint,
            "cell": marker.cell,
            "label": marker.label,
            "cd_x": marker.cd_x,
            "cd_y": marker.cd_y,
            "cd_z": marker.cd_z,
            "voxel_i": marker.voxel_i,
            "voxel_j": marker.voxel_j,
            "voxel_k": marker.voxel_k,
        }
        for marker in markers
    ]
    pd.DataFrame(marker_rows).to_csv(report_dir / f"{args.embryo}_segnuc_markers.csv", index=False)

    frame_rows = [
        {
            "timepoint": plan.timepoint,
            "tracked_cells": len(plan.markers),
            "reference_path": str(plan.reference_path),
            "output_path": str(plan.output_path),
            "shape_i": plan.shape[0],
            "shape_j": plan.shape[1],
            "shape_k": plan.shape[2],
        }
        for plan in plans
    ]
    pd.DataFrame(frame_rows).to_csv(report_dir / f"{args.embryo}_segnuc_frames.csv", index=False)

    dictionary_path = args.extended_dictionary_out or report_dir / f"{args.embryo}_name_dictionary.csv"
    dictionary_path.parent.mkdir(parents=True, exist_ok=True)
    label_to_name = {label: name for name, label in name_to_label.items()}
    pd.Series(label_to_name, name="0").sort_index().to_csv(dictionary_path)

    summary = {
        "embryo": args.embryo,
        "cd_file": str(args.cd_file),
        "reference_dir": str(args.reference_dir),
        "output_dir": str(args.output_dir),
        "source_shape_yxz": list(args.source_shape),
        "frames_written": len(plans),
        "markers_written": len(markers),
        "tracked_cells": len({marker.cell for marker in markers}),
        "dictionary_entries": len(name_to_label),
        "dictionary_extensions": added_cells,
        "extended_dictionary": str(dictionary_path),
        "coordinate_convention": {
            "cd_x_to_nifti_axis": 1,
            "cd_y_to_nifti_axis": 0,
            "cd_z_to_nifti_axis": "reversed 2",
        },
    }
    (report_dir / f"{args.embryo}_segnuc_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    if any(value <= 0 for value in args.source_shape):
        raise ValueError("All --source-shape values must be positive.")

    tracking = load_tracking(args.cd_file)
    original_name_to_label = load_name_dictionary(args.name_dictionary)
    name_to_label, added_cells = extend_name_dictionary(original_name_to_label, tracking["cell"])
    max_label = max(name_to_label.values())
    if max_label > np.iinfo(np.uint16).max:
        raise ValueError(f"Largest label ({max_label}) does not fit in uint16.")

    plans = build_frame_plans(tracking, name_to_label, args)
    marker_count = sum(len(plan.markers) for plan in plans)
    print(
        f"Validated {len(plans)} frames and {marker_count} tracked nuclei for {args.embryo}; "
        f"dictionary extensions={len(added_cells)}."
    )

    if args.dry_run:
        print("Dry run complete. No SegNuc files or reports were written.")
        return

    for index, plan in enumerate(plans, start=1):
        write_segnuc(plan)
        print(f"[{index}/{len(plans)}] wrote {plan.output_path.name} ({len(plan.markers)} markers)")
    write_reports(plans, args, name_to_label, added_cells)
    print(f"Completed SegNuc conversion: {args.output_dir}")


if __name__ == "__main__":
    main()
