"""Compatibility API for the former m2nCGAN NIfTI-to-TIFF helper."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from m2ngan.tools.export_acetree_tifs import export_one, output_paths_for_volume


def _job_from_legacy_parameters(
    para: tuple[str | Path, str | Path, Sequence[int]],
    *,
    force: bool,
) -> tuple[tuple[Path, Path, str, int, tuple[int, int, int], float, bool], list[Path]]:
    source, output_dir, raw_shape_values = para
    source_path = Path(source)
    raw_shape = tuple(int(value) for value in raw_shape_values)
    if len(raw_shape) != 3:
        raise ValueError(f"raw_img_shape must contain three dimensions, got {raw_shape_values!r}")

    name_parts = source_path.name.split(".", 1)[0].split("_")
    if len(name_parts) < 2:
        raise ValueError(f"Cannot parse embryo and timepoint from {source_path}")
    embryo = name_parts[0]
    output_path = Path(output_dir)
    raw_z = raw_shape[-1]
    job = (source_path, output_path, embryo, raw_z, raw_shape, 1.5, force)
    return job, output_paths_for_volume(source_path, output_path, embryo, raw_z)


def seperate_3dniigz_to_2dtif(para):
    """Run the legacy conversion while skipping TIFF slices that already exist."""

    job, output_paths = _job_from_legacy_parameters(para, force=False)
    skipped = sum(path.exists() for path in output_paths)
    status, created = export_one(job)
    if status == "skipped":
        created = 0
    return {
        "source": para[0],
        "created": created,
        "skipped": skipped,
        "total": len(output_paths),
    }


def seperate_3dniigz_to_2dtif_for_mem_and_nuc(para):
    """Run the legacy overwrite-all conversion and preserve its ``None`` return."""

    job, _ = _job_from_legacy_parameters(para, force=True)
    export_one(job)


# Keep the corrected spelling available without removing the historical API typo.
separate_3dniigz_to_2dtif = seperate_3dniigz_to_2dtif
separate_3dniigz_to_2dtif_for_mem_and_nuc = seperate_3dniigz_to_2dtif_for_mem_and_nuc
