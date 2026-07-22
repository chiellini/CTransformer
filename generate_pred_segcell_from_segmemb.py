#!/usr/bin/env python3
"""Generate predicted SegCell volumes from existing CTransformer SegMemb outputs.

This is a fast membrane-to-cell fallback for the cross-organism datasets. It
keeps official/labeled GT in `SegCell/` untouched and writes model-derived
instances to `SegCell_Pred/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage.segmentation import watershed


REPO_ROOT = Path(__file__).resolve().parent
DATA_ROOT = REPO_ROOT / "DataSource" / "Other Oganism Datasets"

DATASETS = {
    "mouse": {
        "segmemb_dir": DATA_ROOT / "Mouse_mTmG_RunDataset_Output" / "mTmGEmb" / "SegMemb",
        "output_dir": DATA_ROOT / "Mouse_mTmG_RunDataset_Output" / "mTmGEmb" / "SegCell_Pred",
        "pattern": "mTmGEmb_*_segMemb.nii.gz",
        "threshold": 204,
        "min_distance": 12,
        "min_size": 500,
        "boundary_width": 1,
    },
    "arabidopsis": {
        "segmemb_dir": DATA_ROOT / "Arabidopsis_RunDataset_Output" / "ArabidopsisEmb" / "SegMemb",
        "output_dir": DATA_ROOT / "Arabidopsis_RunDataset_Output" / "ArabidopsisEmb" / "SegCell_Pred",
        "pattern": "ArabidopsisEmb_*_segMemb.nii.gz",
        "threshold": 204,
        "min_distance": 14,
        "min_size": 2000,
        "boundary_width": 1,
    },
}


def out_name_from_segmemb(path: Path) -> str:
    return path.name.replace("_segMemb.nii.gz", "_segCell.nii.gz")


def remove_small_labels(labels: np.ndarray, min_size: int) -> np.ndarray:
    if min_size <= 1 or labels.max() == 0:
        return labels
    counts = np.bincount(labels.ravel())
    remove = np.where(counts < min_size)[0]
    remove = remove[remove != 0]
    if len(remove):
        labels[np.isin(labels, remove)] = 0
    return labels


def clear_boundary_labels(labels: np.ndarray, width: int) -> np.ndarray:
    if width <= 0 or labels.max() == 0:
        return labels
    mask = np.zeros(labels.shape, dtype=bool)
    mask[:width, :, :] = True
    mask[-width:, :, :] = True
    mask[:, :width, :] = True
    mask[:, -width:, :] = True
    mask[:, :, :width] = True
    mask[:, :, -width:] = True
    boundary_labels = np.unique(labels[mask])
    boundary_labels = boundary_labels[boundary_labels != 0]
    if len(boundary_labels):
        labels[np.isin(labels, boundary_labels)] = 0
    return labels


def relabel_sequential(labels: np.ndarray) -> np.ndarray:
    unique = np.unique(labels)
    unique = unique[unique != 0]
    out = np.zeros(labels.shape, dtype=np.uint16 if len(unique) < 65535 else np.uint32)
    for new_label, old_label in enumerate(unique, start=1):
        out[labels == old_label] = new_label
    return out


def segment_one(segmemb_path: Path, output_path: Path, threshold: int, min_distance: int, min_size: int, boundary_width: int) -> Tuple[int, Tuple[int, int, int]]:
    img = nib.load(str(segmemb_path))
    segmemb = np.asanyarray(img.dataobj)

    membrane = segmemb > threshold
    cell_mask = ~membrane
    cell_mask = ndimage.binary_opening(cell_mask, structure=np.ones((2, 2, 2), dtype=bool))
    cell_mask = ndimage.binary_closing(cell_mask, structure=np.ones((2, 2, 2), dtype=bool))

    distance = ndimage.distance_transform_edt(cell_mask)
    coords = peak_local_max(
        distance,
        labels=cell_mask.astype(np.uint8),
        min_distance=min_distance,
        exclude_border=False,
    )

    markers = np.zeros(segmemb.shape, dtype=np.int32)
    if coords.size:
        markers[tuple(coords.T)] = np.arange(1, coords.shape[0] + 1, dtype=np.int32)
        markers = ndimage.label(markers > 0)[0]
    else:
        markers = ndimage.label(cell_mask)[0]

    labels = watershed(-distance, markers=markers, mask=cell_mask, watershed_line=True)
    labels = remove_small_labels(labels.astype(np.int32, copy=False), min_size=min_size)
    labels = clear_boundary_labels(labels, width=boundary_width)
    labels = relabel_sequential(labels)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(labels, img.affine, img.header), str(output_path))
    return int(labels.max()), tuple(int(x) for x in labels.shape)


def run_dataset(name: str, force: bool = False) -> None:
    cfg = DATASETS[name]
    files = sorted(cfg["segmemb_dir"].glob(cfg["pattern"]))
    out_dir = cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{name}: {len(files)} SegMemb files")
    print(f"  input:  {cfg['segmemb_dir']}")
    print(f"  output: {out_dir}")
    print(f"  threshold={cfg['threshold']}, min_distance={cfg['min_distance']}, min_size={cfg['min_size']}")

    for idx, f in enumerate(files, start=1):
        out = out_dir / out_name_from_segmemb(f)
        if out.exists() and not force:
            continue
        n_labels, shape = segment_one(
            f,
            out,
            threshold=cfg["threshold"],
            min_distance=cfg["min_distance"],
            min_size=cfg["min_size"],
            boundary_width=cfg["boundary_width"],
        )
        if idx <= 5 or idx % 10 == 0 or idx == len(files):
            print(f"  {idx:03d}/{len(files):03d} {out.name}: shape={shape}, labels={n_labels}")

    print(f"  files_on_disk={len(list(out_dir.glob('*_segCell.nii.gz')))}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate predicted SegCell from SegMemb")
    parser.add_argument("--dataset", choices=["mouse", "arabidopsis", "all"], default="all")
    parser.add_argument("--force", action="store_true", help="Overwrite existing predictions")
    args = parser.parse_args()

    datasets = ["mouse", "arabidopsis"] if args.dataset == "all" else [args.dataset]
    for dataset in datasets:
        run_dataset(dataset, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
