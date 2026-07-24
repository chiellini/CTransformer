#!/usr/bin/env python3
"""Compatibility entry point for AceTree TIFF export.

Canonical implementation: ``python -m m2ngan.tools.export_acetree_tifs``.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_repository_root_on_path() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    root_text = str(repository_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)


def main(argv: list[str] | None = None) -> int:
    _ensure_repository_root_on_path()
    from m2ngan.tools.export_acetree_tifs import main as tools_main

    if argv is None:
        return tools_main()
    # Preserve argparse CLI when invoked as a script; tools.main reads sys.argv.
    original = sys.argv
    try:
        sys.argv = [original[0], *argv]
        return tools_main()
    finally:
        sys.argv = original


if __name__ == "__main__":
    raise SystemExit(main())
