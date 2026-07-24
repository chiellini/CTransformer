"""Legacy ``Utils`` import path for small filesystem helpers.

Canonical implementation: ``m2ngan.utils.utils``.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_repository_root_on_path() -> None:
    repository_root = Path(__file__).resolve().parents[2]
    root_text = str(repository_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)


_ensure_repository_root_on_path()

from m2ngan.utils.utils import *  # noqa: F401,F403
