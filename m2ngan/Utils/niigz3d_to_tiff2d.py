"""Legacy ``Utils`` import path for NIfTI → AceTree TIFF conversion.

Canonical implementation lives in ``m2ngan.utils.niigz3d_to_tiff2d`` and
delegates to ``m2ngan.tools.export_acetree_tifs``.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_repository_root_on_path() -> None:
    # m2ngan/Utils/this_file.py → CellAtlas repository root
    repository_root = Path(__file__).resolve().parents[2]
    root_text = str(repository_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)


_ensure_repository_root_on_path()

from m2ngan.utils.niigz3d_to_tiff2d import (  # noqa: E402
    separate_3dniigz_to_2dtif,
    separate_3dniigz_to_2dtif_for_mem_and_nuc,
    seperate_3dniigz_to_2dtif,
    seperate_3dniigz_to_2dtif_for_mem_and_nuc,
)

__all__ = [
    "seperate_3dniigz_to_2dtif",
    "seperate_3dniigz_to_2dtif_for_mem_and_nuc",
    "separate_3dniigz_to_2dtif",
    "separate_3dniigz_to_2dtif_for_mem_and_nuc",
]
