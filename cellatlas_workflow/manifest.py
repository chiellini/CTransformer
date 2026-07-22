"""Dataset manifest schema and canonical-layout scanner.

The manifest makes dataset layout explicit so workflows do not need to guess
paths from embryo names or hard-coded local folders.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class ChannelRecord:
    """One image-like channel for a single timepoint."""

    name: str
    path: str
    role: str
    description: str = ""


@dataclass
class TimepointRecord:
    """All files known for one sample/timepoint."""

    timepoint: str
    channels: Dict[str, ChannelRecord] = field(default_factory=dict)
    ground_truth: Dict[str, str] = field(default_factory=dict)
    tracks: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SampleRecord:
    """A biological sample such as one embryo or one plant organ movie."""

    sample_id: str
    organism: str = "unknown"
    dataset_name: str = ""
    voxel_size: Optional[List[float]] = None
    voxel_unit: str = "um"
    time_unit: str = "frame"
    timepoints: List[TimepointRecord] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetManifest:
    """Top-level dataset manifest."""

    name: str
    root: str
    version: str = "1"
    description: str = ""
    samples: List[SampleRecord] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatasetManifest":
        samples: List[SampleRecord] = []
        for sample_data in data.get("samples", []):
            timepoints: List[TimepointRecord] = []
            for tp_data in sample_data.get("timepoints", []):
                channels = {
                    name: ChannelRecord(**channel_data)
                    for name, channel_data in tp_data.get("channels", {}).items()
                }
                timepoints.append(
                    TimepointRecord(
                        timepoint=tp_data["timepoint"],
                        channels=channels,
                        ground_truth=tp_data.get("ground_truth", {}),
                        tracks=tp_data.get("tracks"),
                        metadata=tp_data.get("metadata", {}),
                    )
                )
            samples.append(
                SampleRecord(
                    sample_id=sample_data["sample_id"],
                    organism=sample_data.get("organism", "unknown"),
                    dataset_name=sample_data.get("dataset_name", ""),
                    voxel_size=sample_data.get("voxel_size"),
                    voxel_unit=sample_data.get("voxel_unit", "um"),
                    time_unit=sample_data.get("time_unit", "frame"),
                    timepoints=timepoints,
                    metadata=sample_data.get("metadata", {}),
                )
            )
        return cls(
            name=data["name"],
            root=data["root"],
            version=data.get("version", "1"),
            description=data.get("description", ""),
            samples=samples,
            metadata=data.get("metadata", {}),
        )

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> "DatasetManifest":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    def validate(self) -> list[str]:
        """Validate that all referenced files exist.

        Returns
        -------
        list of str
            Error messages for missing files. Empty list = valid.
        """
        errors: list[str] = []
        root = Path(self.root)
        for sample in self.samples:
            for tp in sample.timepoints:
                for ch_name, channel in tp.channels.items():
                    fpath = root / channel.path
                    if not fpath.exists():
                        errors.append(
                            f"Missing channel file: {ch_name} at {channel.path} "
                            f"(sample={sample.sample_id}, tp={tp.timepoint})"
                        )
                for gt_key, gt_path in tp.ground_truth.items():
                    fpath = root / gt_path
                    if not fpath.exists():
                        errors.append(
                            f"Missing GT file: {gt_key} at {gt_path} "
                            f"(sample={sample.sample_id}, tp={tp.timepoint})"
                        )
        return errors

    def filter(
        self,
        sample_ids: Optional[list[str]] = None,
        timepoints: Optional[list[str]] = None,
        channels: Optional[list[str]] = None,
        has_gt: Optional[list[str]] = None,
    ) -> "DatasetManifest":
        """Return a new manifest filtered by criteria.

        Parameters
        ----------
        sample_ids : list of str, optional
            Keep only these sample IDs.
        timepoints : list of str, optional
            Keep only these timepoint labels.
        channels : list of str, optional
            Keep only these channel names (does not filter timepoints that
            have none of the channels, but filters the channels dict).
        has_gt : list of str, optional
            Keep only timepoints that have ALL of these GT keys.

        Returns
        -------
        DatasetManifest
        """
        filtered_samples: list[SampleRecord] = []
        for sample in self.samples:
            if sample_ids and sample.sample_id not in sample_ids:
                continue

            filtered_tps: list[TimepointRecord] = []
            for tp in sample.timepoints:
                if timepoints and tp.timepoint not in timepoints:
                    continue
                if has_gt and not all(k in tp.ground_truth for k in has_gt):
                    continue

                if channels:
                    filtered_channels = {
                        k: v for k, v in tp.channels.items() if k in channels
                    }
                    new_tp = TimepointRecord(
                        timepoint=tp.timepoint,
                        channels=filtered_channels,
                        ground_truth=tp.ground_truth,
                        tracks=tp.tracks,
                        metadata=tp.metadata,
                    )
                else:
                    new_tp = tp
                filtered_tps.append(new_tp)

            if filtered_tps:
                filtered_samples.append(
                    SampleRecord(
                        sample_id=sample.sample_id,
                        organism=sample.organism,
                        dataset_name=sample.dataset_name,
                        voxel_size=sample.voxel_size,
                        voxel_unit=sample.voxel_unit,
                        time_unit=sample.time_unit,
                        timepoints=filtered_tps,
                        metadata=sample.metadata,
                    )
                )

        return DatasetManifest(
            name=f"{self.name}_filtered",
            root=self.root,
            version=self.version,
            description=f"Filtered from {self.name}",
            samples=filtered_samples,
            metadata=self.metadata,
        )

    def sample_ids(self) -> list[str]:
        """Return list of sample IDs in this manifest."""
        return [s.sample_id for s in self.samples]

    def total_timepoints(self) -> int:
        """Return total number of timepoints across all samples."""
        return sum(len(s.timepoints) for s in self.samples)

    def channel_names(self) -> set[str]:
        """Return the set of all channel names appearing in the manifest."""
        names: set[str] = set()
        for sample in self.samples:
            for tp in sample.timepoints:
                names.update(tp.channels.keys())
        return names


def merge_manifests(manifests: list[DatasetManifest], name: str = "merged") -> DatasetManifest:
    """Merge multiple manifests into one.

    The root is taken from the first manifest. If manifests have different
    roots, sample paths are preserved as-is (absolute or relative to their
    respective roots).

    Parameters
    ----------
    manifests : list of DatasetManifest
    name : str
        Name for the merged manifest.

    Returns
    -------
    DatasetManifest
    """
    all_samples: list[SampleRecord] = []
    for m in manifests:
        all_samples.extend(m.samples)

    return DatasetManifest(
        name=name,
        root=manifests[0].root if manifests else "",
        description=f"Merged from {len(manifests)} manifests",
        samples=all_samples,
    )


def filter_manifest(
    manifest: DatasetManifest,
    sample_ids: Optional[list[str]] = None,
    timepoints: Optional[list[str]] = None,
    channels: Optional[list[str]] = None,
    has_gt: Optional[list[str]] = None,
) -> DatasetManifest:
    """Convenience function for manifest filtering (delegates to DatasetManifest.filter)."""
    return manifest.filter(
        sample_ids=sample_ids,
        timepoints=timepoints,
        channels=channels,
        has_gt=has_gt,
    )


def validate_manifest(manifest: DatasetManifest) -> list[str]:
    """Convenience function for manifest validation (delegates to DatasetManifest.validate)."""
    return manifest.validate()


def _timepoint_from_filename(path: Path) -> Optional[str]:
    parts = path.name.split("_")
    if len(parts) < 2:
        return None
    return parts[1]


def _relative(root: Path, path: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def scan_canonical_layout(
    root: Path,
    name: Optional[str] = None,
    organism: str = "unknown",
    dataset_name: str = "",
    voxel_size: Optional[List[float]] = None,
) -> DatasetManifest:
    """Scan a canonical `RawMemb/RawNuc/SegMemb/SegCell` dataset layout."""

    root = root.resolve()
    samples: List[SampleRecord] = []
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    for sample_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        timepoint_map: Dict[str, TimepointRecord] = {}

        def get_tp(tp: str) -> TimepointRecord:
            if tp not in timepoint_map:
                timepoint_map[tp] = TimepointRecord(timepoint=tp)
            return timepoint_map[tp]

        channel_specs = [
            ("RawMemb", "raw_memb", "raw_membrane", ["*_rawMemb.nii.gz", "*_rawMemb.tif", "*_rawMemb.tiff"]),
            ("RawNuc", "raw_nuc", "raw_nucleus", ["*_rawNuc.nii.gz", "*_rawNuc.tif", "*_rawNuc.tiff"]),
            ("SegMemb", "seg_memb", "pred_membrane", ["*_segMemb.nii.gz", "*_segMemb.tif", "*_segMemb.tiff"]),
            ("SegCell", "seg_cell", "pred_cell_instance", ["*_segCell.nii.gz", "*_segCell.tif", "*_segCell.tiff"]),
            ("AnnotatedNuc", "annotated_nuc", "nucleus_marker", ["*_annotatedNuc.nii.gz", "*_annotatedNuc.tif", "*_annotatedNuc.tiff"]),
            ("SegMembGT", "seg_memb_gt", "gt_membrane", ["*.nii.gz", "*.tif", "*.tiff"]),
            ("SegCellGT", "seg_cell_gt", "gt_cell_instance", ["*.nii.gz", "*.tif", "*.tiff"]),
        ]

        for folder, channel_name, role, patterns in channel_specs:
            folder_path = sample_dir / folder
            if not folder_path.exists():
                continue
            files = []
            for pattern in patterns:
                files.extend(folder_path.glob(pattern))
            for file_path in sorted(set(files)):
                tp = _timepoint_from_filename(file_path)
                if tp is None:
                    continue
                record = get_tp(tp)
                channel = ChannelRecord(
                    name=channel_name,
                    path=_relative(root, file_path),
                    role=role,
                )
                if role.startswith("gt_"):
                    record.ground_truth[channel_name] = channel.path
                else:
                    record.channels[channel_name] = channel

        protein_dir = sample_dir / "ProteinChannels"
        if protein_dir.exists():
            for channel_dir in sorted([p for p in protein_dir.iterdir() if p.is_dir()]):
                files = list(channel_dir.glob("*.nii.gz")) + list(channel_dir.glob("*.tif")) + list(channel_dir.glob("*.tiff"))
                for file_path in sorted(files):
                    tp = _timepoint_from_filename(file_path)
                    if tp is None:
                        continue
                    record = get_tp(tp)
                    record.channels[channel_dir.name] = ChannelRecord(
                        name=channel_dir.name,
                        path=_relative(root, file_path),
                        role="protein",
                    )

        if timepoint_map:
            samples.append(
                SampleRecord(
                    sample_id=sample_dir.name,
                    organism=organism,
                    dataset_name=dataset_name or (name or root.name),
                    voxel_size=voxel_size,
                    timepoints=[timepoint_map[tp] for tp in sorted(timepoint_map.keys())],
                )
            )

    return DatasetManifest(
        name=name or root.name,
        root=str(root),
        description="Generated from canonical CellAtlas layout",
        samples=samples,
    )
