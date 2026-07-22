"""Version guard for the AceTree-compatible TIFF writer."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version


EXPECTED_TIFFFILE_VERSION = "2021.11.2"


def require_tifffile_version() -> str:
    try:
        installed = version("tifffile")
    except PackageNotFoundError as exc:
        raise RuntimeError(
            f"AceTree TIFF export requires tifffile=={EXPECTED_TIFFFILE_VERSION}; tifffile is not installed"
        ) from exc
    if installed != EXPECTED_TIFFFILE_VERSION:
        raise RuntimeError(
            "AceTree TIFF export is byte-format sensitive: "
            f"expected tifffile=={EXPECTED_TIFFFILE_VERSION}, found {installed}"
        )
    return installed
