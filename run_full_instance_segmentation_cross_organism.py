#!/usr/bin/env python3
"""Run the original full CTransformer membrane-to-cell post-processing.

This wrapper calls segmentation_utils.ProcessLib.instance_segmentation_watershed()
directly and writes to SegCell_Full/ so existing GT SegCell/ and fast fallback
SegCell_Pred/ are not overwritten.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

from tqdm import tqdm

from segmentation_utils.ProcessLib import instance_segmentation_watershed


REPO_ROOT = Path(__file__).resolve().parent
DATA_ROOT = REPO_ROOT / "DataSource" / "Other Oganism Datasets"

DATASETS = {
    "mouse": {
        "segmemb_dir": DATA_ROOT / "Mouse_mTmG_RunDataset_Output" / "mTmGEmb" / "SegMemb",
        "output_dir": DATA_ROOT / "Mouse_mTmG_RunDataset_Output" / "mTmGEmb" / "SegCell_Full",
        "pattern": "mTmGEmb_*_segMemb.nii.gz",
        "output_data_path": DATA_ROOT / "Mouse_mTmG_RunDataset_Output",
        "local_max_h": 1,
        "edge_cutoff": 10,
        "threshold": 204,
    },
    "arabidopsis": {
        "segmemb_dir": DATA_ROOT / "Arabidopsis_RunDataset_Output" / "ArabidopsisEmb" / "SegMemb",
        "output_dir": DATA_ROOT / "Arabidopsis_RunDataset_Output" / "ArabidopsisEmb" / "SegCell_Full",
        "pattern": "ArabidopsisEmb_*_segMemb.nii.gz",
        "output_data_path": DATA_ROOT / "Arabidopsis_RunDataset_Output",
        "local_max_h": 1,
        "edge_cutoff": 10,
        "threshold": 204,
    },
}


class Args(dict):
    """dict with attribute access, matching the project's integrated_args usage."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def run_dataset(name: str, force: bool, limit: int | None) -> None:
    cfg = DATASETS[name]
    segmemb_files = sorted(cfg["segmemb_dir"].glob(cfg["pattern"]))
    if limit is not None:
        segmemb_files = segmemb_files[:limit]
    out_dir = cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    args = Args(
        workflow_step="3_RUN",
        is_4D=False,
        is_nuc_labelled=False,
        is_nuc_predicted=False,
        output_data_path=str(cfg["output_data_path"]),
        membrane_threshold=cfg["threshold"],
        watershed_local_max_h=cfg["local_max_h"],
        watershed_edge_cutoff=cfg["edge_cutoff"],
    )

    print(f"\n{name}: running full instance_segmentation_watershed")
    print(f"  input:  {cfg['segmemb_dir']}")
    print(f"  output: {out_dir}")
    print(f"  files:  {len(segmemb_files)}")
    print(f"  threshold={cfg['threshold']} local_max_h={cfg['local_max_h']} edge_cutoff={cfg['edge_cutoff']}")

    done = 0
    skipped = 0
    for segmemb_path in tqdm(segmemb_files, desc=f"{name} full membrane2cell"):
        expected = out_dir / segmemb_path.name.replace("_segMemb.nii.gz", "_segCell.nii.gz")
        if expected.exists() and not force:
            skipped += 1
            continue
        instance_segmentation_watershed([str(out_dir), str(segmemb_path), None, args])
        done += 1

    print(f"  done={done}, skipped={skipped}, files_on_disk={len(list(out_dir.glob('*_segCell.nii.gz')))}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run original full membrane-to-cell segmentation")
    parser.add_argument("--dataset", choices=["mouse", "arabidopsis", "all"], default="all")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Optional first-N files for smoke tests")
    args = parser.parse_args()

    datasets = ["mouse", "arabidopsis"] if args.dataset == "all" else [args.dataset]
    for dataset in datasets:
        run_dataset(dataset, force=args.force, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
