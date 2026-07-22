"""Dataset adapters that convert external data into CellAtlas canonical layout."""

from __future__ import annotations

import os
import re
import shutil
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from .manifest import DatasetManifest, scan_canonical_layout


TIMEPOINT_RE = re.compile(r"_(\d{3,})_")


@dataclass
class AdapterResult:
    output_root: Path
    manifest: DatasetManifest
    copied: int = 0
    linked: int = 0
    skipped: int = 0


def _timepoint_from_name(path: Path) -> Optional[str]:
    match = TIMEPOINT_RE.search(path.name)
    if match:
        return match.group(1)
    parts = path.stem.split("_")
    for part in parts:
        if part.isdigit():
            return part.zfill(3)
    return None


def _write_or_link(src: Path, dst: Path, mode: str, overwrite: bool) -> str:
    if dst.exists() or dst.is_symlink():
        if not overwrite:
            return "skipped"
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        os.symlink(src.resolve(), dst)
        return "linked"
    shutil.copy2(src, dst)
    return "copied"


def _save_nifti(array: np.ndarray, path: Path) -> None:
    import nibabel as nib

    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(array, affine=np.eye(4))
    nib.save(img, str(path))


def _find_files(root: Path, patterns: Iterable[str]) -> list[Path]:
    files: list[Path] = []
    for pattern in patterns:
        files.extend(root.rglob(pattern))
    return sorted(set(files))


def adapt_generic_nifti(
    input_root: Path,
    output_root: Path,
    sample_id: str,
    organism: str = "unknown",
    raw_memb_glob: str = "*rawMemb*.nii.gz",
    raw_nuc_glob: Optional[str] = "*rawNuc*.nii.gz",
    protein_glob: Optional[str] = None,
    protein_name: str = "protein",
    mode: str = "symlink",
    overwrite: bool = False,
) -> AdapterResult:
    """Convert a folder of NIfTI files into canonical layout for one sample."""

    copied = linked = skipped = 0
    sample_root = output_root / sample_id

    def add_count(status: str) -> None:
        nonlocal copied, linked, skipped
        if status == "copied":
            copied += 1
        elif status == "linked":
            linked += 1
        else:
            skipped += 1

    for src in sorted(input_root.rglob(raw_memb_glob)):
        tp = _timepoint_from_name(src)
        if tp is None:
            skipped += 1
            continue
        dst = sample_root / "RawMemb" / f"{sample_id}_{tp}_rawMemb.nii.gz"
        add_count(_write_or_link(src, dst, mode=mode, overwrite=overwrite))

    if raw_nuc_glob:
        for src in sorted(input_root.rglob(raw_nuc_glob)):
            tp = _timepoint_from_name(src)
            if tp is None:
                skipped += 1
                continue
            dst = sample_root / "RawNuc" / f"{sample_id}_{tp}_rawNuc.nii.gz"
            add_count(_write_or_link(src, dst, mode=mode, overwrite=overwrite))

    if protein_glob:
        for src in sorted(input_root.rglob(protein_glob)):
            tp = _timepoint_from_name(src)
            if tp is None:
                skipped += 1
                continue
            dst = sample_root / "ProteinChannels" / protein_name / f"{sample_id}_{tp}_{protein_name}.nii.gz"
            add_count(_write_or_link(src, dst, mode=mode, overwrite=overwrite))

    manifest = scan_canonical_layout(output_root, name=output_root.name, organism=organism)
    return AdapterResult(output_root=output_root, manifest=manifest, copied=copied, linked=linked, skipped=skipped)


def adapt_plantseg_h5(
    input_root: Path,
    output_root: Path,
    sample_prefix: str = "plantseg",
    organism: str = "Arabidopsis thaliana",
    raw_key: str = "raw",
    label_key: str = "label",
    overwrite: bool = False,
) -> AdapterResult:
    """Convert PlantSeg HDF5 files containing `raw` and `label` datasets."""

    import h5py

    copied = linked = skipped = 0
    files = _find_files(input_root, ["*.h5", "*.hdf5"])
    for idx, h5_path in enumerate(files, 1):
        sample_id = f"{sample_prefix}_{idx:03d}"
        tp = "001"
        raw_dst = output_root / sample_id / "RawMemb" / f"{sample_id}_{tp}_rawMemb.nii.gz"
        gt_dst = output_root / sample_id / "SegCellGT" / f"{sample_id}_{tp}_segCellGT.nii.gz"
        if raw_dst.exists() and gt_dst.exists() and not overwrite:
            skipped += 1
            continue
        with h5py.File(h5_path, "r") as handle:
            if raw_key not in handle:
                skipped += 1
                continue
            raw = np.asarray(handle[raw_key])
            _save_nifti(raw, raw_dst)
            copied += 1
            if label_key in handle:
                label = np.asarray(handle[label_key])
                _save_nifti(label.astype(np.uint16, copy=False), gt_dst)
                copied += 1

    manifest = scan_canonical_layout(output_root, name=output_root.name, organism=organism)
    return AdapterResult(output_root=output_root, manifest=manifest, copied=copied, linked=linked, skipped=skipped)


def index_zebrahub_like_dataset(
    input_root: Path,
    output_root: Path,
    sample_id: str,
    organism: str = "Danio rerio",
    membrane_patterns: Optional[list[str]] = None,
    nuclei_patterns: Optional[list[str]] = None,
    protein_patterns: Optional[list[str]] = None,
    mode: str = "symlink",
    overwrite: bool = False,
) -> AdapterResult:
    """Index zebrafish/OME-style exports when channels are already separated.

    This adapter is intentionally conservative: it does not attempt to decode raw
    OME-Zarr arrays. It links/copies exported NIfTI/TIFF stacks into canonical
    folders, preserving a manifest for downstream pipeline steps.
    """

    membrane_patterns = membrane_patterns or ["*membrane*.nii.gz", "*memb*.nii.gz", "*membrane*.tif", "*memb*.tif"]
    nuclei_patterns = nuclei_patterns or ["*nuc*.nii.gz", "*nuclei*.nii.gz", "*nuc*.tif", "*nuclei*.tif"]
    protein_patterns = protein_patterns or ["*protein*.nii.gz", "*reporter*.nii.gz", "*protein*.tif", "*reporter*.tif"]

    copied = linked = skipped = 0
    sample_root = output_root / sample_id

    def add_count(status: str) -> None:
        nonlocal copied, linked, skipped
        if status == "copied":
            copied += 1
        elif status == "linked":
            linked += 1
        else:
            skipped += 1

    def process(patterns: list[str], folder: str, suffix: str, protein_name: Optional[str] = None) -> None:
        for src in _find_files(input_root, patterns):
            tp = _timepoint_from_name(src) or f"{len(list((sample_root / folder).glob('*'))) + 1:03d}"
            if src.suffix.lower() in {".tif", ".tiff"}:
                out_name = f"{sample_id}_{tp}_{suffix}.tif"
            else:
                out_name = f"{sample_id}_{tp}_{suffix}.nii.gz"
            if protein_name:
                dst = sample_root / "ProteinChannels" / protein_name / out_name
            else:
                dst = sample_root / folder / out_name
            add_count(_write_or_link(src, dst, mode=mode, overwrite=overwrite))

    process(membrane_patterns, "RawMemb", "rawMemb")
    process(nuclei_patterns, "RawNuc", "rawNuc")
    process(protein_patterns, "ProteinChannels", "protein", protein_name="protein")

    manifest = scan_canonical_layout(output_root, name=output_root.name, organism=organism)
    return AdapterResult(output_root=output_root, manifest=manifest, copied=copied, linked=linked, skipped=skipped)


# ---------------------------------------------------------------------------
# New adapters for cross-species validation
# ---------------------------------------------------------------------------


def adapt_ascidian_tar(
    tar_paths: list[Path],
    output_root: Path,
    sample_prefix: str = "ascidian",
    organism: str = "Phallusia mammillata",
    extract_raw: bool = True,
    mode: str = "symlink",
    overwrite: bool = False,
) -> AdapterResult:
    """Adapt ascidian/Phallusia data from tar archives into canonical layout.

    Handles the First Revision data packages (8223890/, 8235479/) which contain:
    - Astec-pm*_raw.tar.gz: raw microscopy data
    - Astec-pm*_fuse.tar.gz: fused/processed data
    - Phmamm-*-v2_intrareg_fuse_*.tar.gz: Phallusia intra-registered fused data

    Parameters
    ----------
    tar_paths : list of Path
        Paths to tar.gz archives to extract and adapt.
    output_root : Path
        Output canonical layout root.
    sample_prefix : str
        Prefix for generated sample IDs.
    organism : str
        Organism name for manifest metadata.
    extract_raw : bool
        If True, extract tar contents to temp dir for scanning. If False,
        treat tar_paths as already-extracted directories.
    mode : str
        "symlink" or "copy" for how to place files.
    overwrite : bool
        Overwrite existing output files.

    Returns
    -------
    AdapterResult
    """
    copied = linked = skipped = 0
    temp_dir = None

    if extract_raw:
        temp_dir = Path(tempfile.mkdtemp(prefix="cellatlas_ascidian_"))
    else:
        temp_dir = tar_paths[0].parent if tar_paths else Path(".")

    sample_idx = 1
    unlinked_manifests: list[DatasetManifest] = []

    for tar_path in tar_paths:
        if not tar_path.exists():
            continue

        # Determine sample type from filename
        name = tar_path.name.replace(".tar.gz", "").replace(".tar", "")
        is_fuse = "fuse" in name.lower()
        is_raw = "raw" in name.lower()
        is_phmamm = "phmamm" in name.lower() or "Phmamm" in str(tar_path)

        sample_id = f"{sample_prefix}_{sample_idx:02d}"
        if is_phmamm:
            sample_id = f"phmamm_{sample_idx:02d}"
        elif name.lower().startswith("astec"):
            sample_id = name.split("_")[0].lower() if "_" in name else f"astec_{sample_idx:02d}"

        if extract_raw:
            extract_dir = temp_dir / name
            extract_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(str(tar_path), "r:gz") as tf:
                tf.extractall(path=str(extract_dir))

            input_dir = extract_dir
        else:
            input_dir = tar_path.parent / name if tar_path.is_file() else tar_path

        # Try to find NIfTI/TIFF files within the extracted tree
        nifti_patterns = ["*.nii.gz", "*.nii", "*.tif", "*.tiff"]
        all_files = _find_files(input_dir, nifti_patterns)

        if not all_files:
            skipped += 1
            continue

        # Classify files into membrane/nuclei/protein based on naming heuristics
        sample_root = output_root / sample_id

        for src in all_files:
            sname = src.name.lower()
            tp = _timepoint_from_name(src) or "001"

            if any(k in sname for k in ["memb", "membrane", "rawmemb", "cellmemb"]):
                dst = sample_root / "RawMemb" / f"{sample_id}_{tp}_rawMemb.nii.gz"
            elif any(k in sname for k in ["nuc", "nuclei", "rawnuc", "dapi", "hoechst"]):
                dst = sample_root / "RawNuc" / f"{sample_id}_{tp}_rawNuc.nii.gz"
            elif any(k in sname for k in ["segcell", "label", "instance", "gt"]):
                dst = sample_root / "SegCellGT" / f"{sample_id}_{tp}_segCellGT.nii.gz"
            elif any(k in sname for k in ["segmemb", "predmemb", "mask"]):
                dst = sample_root / "SegMemb" / f"{sample_id}_{tp}_segMemb.nii.gz"
            elif any(k in sname for k in ["protein", "gfp", "rfp", "mcherry", "pie1", "lin12", "hmr"]):
                protein_name = "protein"
                for probe in ["gfp", "rfp", "mcherry", "pie1", "pie-1", "lin12", "lin-12", "hmr", "hmr-1"]:
                    if probe in sname:
                        protein_name = probe.replace("-", "").upper()
                        break
                dst = sample_root / "ProteinChannels" / protein_name / f"{sample_id}_{tp}_{protein_name}.nii.gz"
            else:
                dst = sample_root / "Other" / src.name

            if src.suffix.lower() in {".tif", ".tiff"}:
                dst = dst.with_suffix(".tif")

            if str(src) == str(dst):
                skipped += 1
                continue

            result = _write_or_link(src, dst, mode=mode, overwrite=overwrite)
            if result == "copied":
                copied += 1
            elif result == "linked":
                linked += 1
            else:
                skipped += 1

        sample_idx += 1

    manifest = scan_canonical_layout(output_root, name=output_root.name, organism=organism)

    # Cleanup temp dir
    if extract_raw and temp_dir:
        import shutil as _shutil
        _shutil.rmtree(temp_dir, ignore_errors=True)

    return AdapterResult(output_root=output_root, manifest=manifest, copied=copied, linked=linked, skipped=skipped)


def adapt_ometiff(
    input_root: Path,
    output_root: Path,
    sample_id: str,
    organism: str = "unknown",
    channel_map: Optional[dict[str, str]] = None,
    mode: str = "symlink",
    overwrite: bool = False,
) -> AdapterResult:
    """Adapt OME-TIFF files into canonical layout.

    OME-TIFF files are multi-channel TIFFs common in microscopy pipelines
    (e.g., from FIJI/ImageJ, OMERO exports). This adapter converts each
    OME-TIFF into per-channel NIfTI files.

    Parameters
    ----------
    input_root : Path
        Directory containing .ome.tif or .ome.tiff files.
    output_root : Path
        Output canonical layout root.
    sample_id : str
        Sample identifier.
    organism : str
        Organism name.
    channel_map : dict, optional
        Mapping of channel index -> canonical folder name.
        E.g., {0: "RawMemb", 1: "RawNuc", 2: "ProteinChannels/hmr1"}.
        If None, uses tifffile metadata to guess channel names.
    mode : str
        "symlink" or "copy". For OME-TIFF, "copy" is used for converted NIfTI.
    overwrite : bool
        Overwrite existing files.

    Returns
    -------
    AdapterResult
    """
    try:
        import tifffile
    except ImportError:
        raise ImportError(
            "tifffile is required for OME-TIFF adaptation. "
            "Install with: pip install tifffile"
        )

    copied = linked = skipped = 0
    sample_root = output_root / sample_id

    patterns = ["*.ome.tif", "*.ome.tiff", "*.tif", "*.tiff"]
    all_tiffs = _find_files(input_root, patterns)

    if not all_tiffs:
        return AdapterResult(
            output_root=output_root,
            manifest=scan_canonical_layout(output_root, name=output_root.name, organism=organism),
            copied=0, linked=0, skipped=0,
        )

    for tiff_path in all_tiffs:
        tp = _timepoint_from_name(tiff_path)
        if tp is None:
            # Use sequential numbering if no TP found
            tp = f"{len(list(sample_root.glob('*/*.nii.gz'))) + 1:03d}"

        try:
            img = tifffile.imread(str(tiff_path))
        except Exception:
            skipped += 1
            continue

        # Handle multi-channel data
        if img.ndim == 3:
            # Single channel: shape (Z, Y, X)
            dst = sample_root / "RawMemb" / f"{sample_id}_{tp}_rawMemb.nii.gz"
            _save_nifti(img, dst)
            copied += 1
        elif img.ndim == 4:
            # Multi-channel: shape (C, Z, Y, X) or (Z, C, Y, X)
            # Assume (C, Z, Y, X) for OME-TIFF
            n_channels = img.shape[0]
            if channel_map is None:
                # Auto-assign: channel 0 -> RawMemb, rest -> ProteinChannels/ch<N>
                auto_map = {0: "RawMemb"}
                for c in range(1, n_channels):
                    auto_map[c] = f"ProteinChannels/ch{c}"
                ch_map = auto_map
            else:
                ch_map = channel_map

            for c in range(n_channels):
                folder = ch_map.get(c, f"ProteinChannels/ch{c}")
                ch_name = Path(folder).name
                if folder.startswith("RawMemb") or folder == "RawMemb":
                    suffix = "rawMemb"
                elif folder.startswith("RawNuc") or folder == "RawNuc":
                    suffix = "rawNuc"
                else:
                    suffix = ch_name

                dst = sample_root / folder / f"{sample_id}_{tp}_{suffix}.nii.gz"
                _save_nifti(img[c].astype(np.float32, copy=False), dst)
                copied += 1
        elif img.ndim == 5:
            # Shape (T, C, Z, Y, X) - treat each timepoint separately
            n_time = img.shape[0]
            n_channels = img.shape[1]
            for t in range(n_time):
                tp_idx = str(int(tp) + t).zfill(max(3, len(str(tp))))
                for c in range(n_channels):
                    folder = f"ProteinChannels/ch{c}"
                    if c == 0:
                        folder = "RawMemb"
                    suffix = "rawMemb" if folder == "RawMemb" else f"ch{c}"
                    dst = sample_root / folder / f"{sample_id}_{tp_idx}_{suffix}.nii.gz"
                    _save_nifti(img[t, c].astype(np.float32, copy=False), dst)
                    copied += 1
        else:
            skipped += 1

    manifest = scan_canonical_layout(output_root, name=output_root.name, organism=organism)
    return AdapterResult(output_root=output_root, manifest=manifest, copied=copied, linked=linked, skipped=skipped)


def adapt_multichannel_zarr(
    input_root: Path,
    output_root: Path,
    sample_id: str,
    organism: str = "Danio rerio",
    channel_names: Optional[dict[int, tuple[str, str]]] = None,
    overwrite: bool = False,
) -> AdapterResult:
    """Convert OME-Zarr or multi-resolution zarr datasets into canonical NIfTI layout.

    For full OME-Zarr decoding, this adapter extracts the highest resolution
    pyramid level and saves it as a NIfTI volume.

    Parameters
    ----------
    input_root : Path
        Directory containing .zarr directories.
    output_root : Path
        Output canonical layout root.
    sample_id : str
        Sample identifier.
    organism : str
        Organism name.
    channel_names : dict, optional
        Mapping of channel index -> (folder_name, suffix).
        E.g., {0: ("RawMemb", "rawMemb"), 1: ("RawNuc", "rawNuc")}.
        Default: channel 0 -> RawMemb, rest -> ProteinChannels.
    overwrite : bool
        Overwrite existing files.

    Returns
    -------
    AdapterResult
    """
    try:
        import zarr
    except ImportError:
        raise ImportError(
            "zarr is required for Zarr adaptation. "
            "Install with: pip install zarr"
        )

    copied = linked = skipped = 0
    zarr_dirs = [p for p in input_root.iterdir() if p.is_dir() and p.suffix == ".zarr"]
    zarr_dirs.extend([p for p in input_root.iterdir() if p.is_dir() and (p / ".zarray").exists()])

    if not zarr_dirs:
        # Also check for OME-Zarr structure (.zattrs at root)
        if (input_root / ".zattrs").exists() or (input_root / "OME").exists():
            zarr_dirs = [input_root]

    sample_root = output_root / sample_id

    for zarr_dir in zarr_dirs:
        tp = _timepoint_from_name(zarr_dir) or "001"

        try:
            root_group = zarr.open(str(zarr_dir), mode="r")
        except Exception:
            skipped += 1
            continue

        # Try to find the data array
        data_array = None
        if isinstance(root_group, zarr.Array):
            data_array = root_group
        elif hasattr(root_group, "arrays"):
            # OME-Zarr multiscale spec: look for "0" (highest resolution)
            for key in ["0", "s0", "resolution_0"]:
                if key in root_group:
                    data_array = root_group[key]
                    break
            if data_array is None and len(root_group) > 0:
                # Take the first array-like child
                for key, value in root_group.items():
                    if isinstance(value, zarr.Array):
                        data_array = value
                        break

        if data_array is None:
            skipped += 1
            continue

        # Determine dimensions
        arr = np.asarray(data_array[:])
        # OME-Zarr order is typically (T, C, Z, Y, X)

        if arr.ndim == 3:
            # Single channel 3D
            _save_nifti(arr, sample_root / "RawMemb" / f"{sample_id}_{tp}_rawMemb.nii.gz")
            copied += 1
        elif arr.ndim == 4:
            # (C, Z, Y, X) or (T, Z, Y, X) — assume (C, Z, Y, X)
            n_channels = arr.shape[0]
            if channel_names is None:
                ch_names = {0: ("RawMemb", "rawMemb")}
                for c in range(1, n_channels):
                    ch_names[c] = ("ProteinChannels", f"ch{c}")
            else:
                ch_names = channel_names

            for c in range(n_channels):
                folder, suffix = ch_names.get(c, ("ProteinChannels", f"ch{c}"))
                if "/" in folder:
                    dst = sample_root / folder / f"{sample_id}_{tp}_{suffix}.nii.gz"
                else:
                    dst = sample_root / folder / f"{sample_id}_{tp}_{suffix}.nii.gz"
                _save_nifti(arr[c].astype(np.float32, copy=False), dst)
                copied += 1
        elif arr.ndim == 5:
            # (T, C, Z, Y, X)
            n_time, n_channels = arr.shape[0], arr.shape[1]
            if channel_names is None:
                ch_names = {0: ("RawMemb", "rawMemb")}
                for c in range(1, n_channels):
                    ch_names[c] = ("ProteinChannels", f"ch{c}")
                ch_names_map = ch_names
            else:
                ch_names_map = channel_names

            for t in range(n_time):
                tp_idx = str(int(tp) + t).zfill(max(3, len(str(tp))))
                for c in range(n_channels):
                    folder, suffix = ch_names_map.get(c, ("ProteinChannels", f"ch{c}"))
                    dst = sample_root / folder / f"{sample_id}_{tp_idx}_{suffix}.nii.gz"
                    _save_nifti(arr[t, c].astype(np.float32, copy=False), dst)
                    copied += 1

    manifest = scan_canonical_layout(output_root, name=output_root.name, organism=organism)
    return AdapterResult(output_root=output_root, manifest=manifest, copied=copied, linked=linked, skipped=skipped)
