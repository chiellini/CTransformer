#!/usr/bin/env python
"""Orchestrate four one-shot Arabidopsis folds for three segmentation models."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
DATA_ROOT = REPO_ROOT / "DataSource/Other Oganism Datasets/Arabidopsis_OneShot"
OUTPUT_ROOT = REPO_ROOT / "OutputData/Arabidopsis_OneShot"
CKPT_ROOT = REPO_ROOT / "ckpts/Arabidopsis_OneShot"
RAW_DIR = (
    REPO_ROOT
    / "DataSource/Other Oganism Datasets/Arabidopsis_RunDataset/ArabidopsisEmb/RawMemb"
)
GT_DIR = (
    REPO_ROOT
    / "DataSource/Other Oganism Datasets/Arabidopsis_RunDataset_Output/ArabidopsisEmb/SegCell"
)
SAMPLE_IDS = ("001", "002", "003", "004")
METHODS = ("stunetr", "dmfnet_1ch", "cellpose3d")


def _run(command: list[str]) -> None:
    print("\n$ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=str(REPO_ROOT), check=True)


def _parse_list(value: str, allowed: tuple[str, ...]) -> list[str]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    invalid = [item for item in items if item not in allowed]
    if invalid:
        raise ValueError(f"Invalid values {invalid}; allowed={allowed}")
    return items


def _paths(train_id: str) -> dict[str, Path]:
    fold = f"fold_train_{train_id}"
    return {
        "data": DATA_ROOT / fold,
        "output": OUTPUT_ROOT / fold,
        "checkpoint": CKPT_ROOT / fold,
    }


def _prepare(train_id: str, python: str, force: bool) -> None:
    paths = _paths(train_id)
    command = [
        python,
        "prepare_mouse_finetune_data.py",
        "--raw-root",
        str(RAW_DIR),
        "--segcell-root",
        str(GT_DIR),
        "--out-root",
        str(paths["data"]),
        "--train-tps",
        str(int(train_id)),
        "--val-tps",
        "",
        "--embryo-name",
        "ArabidopsisEmb",
    ]
    if force:
        command.append("--overwrite")
    _run(command)


def _train(train_id: str, method: str, python: str, device: str, force: bool) -> None:
    paths = _paths(train_id)
    checkpoint_dir = paths["checkpoint"] / method
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if method == "stunetr":
        output = checkpoint_dir / "model_last.pth"
        command = [
            python,
            "finetune_arabidopsis_stunetr.py",
            "--train-id",
            train_id,
            "--output",
            str(output),
            "--steps",
            "120",
            "--roi-size",
            "128",
            "128",
            "128",
            "--lr",
            "1e-5",
            "--seed",
            "1024",
            "--device",
            device,
        ]
    elif method == "dmfnet_1ch":
        output = checkpoint_dir / "model_last.pth"
        command = [
            python,
            "finetune_mouse_dmfnet1ch.py",
            "--train-root",
            str(paths["data"] / "dmfnet_1ch/training"),
            "--pretrained",
            str(REPO_ROOT / "ckpts/DMFNet/model_last.pth"),
            "--output",
            str(output),
            "--steps",
            "120",
            "--crop-size",
            "96",
            "96",
            "96",
            "--lr",
            "1e-4",
            "--seed",
            "1024",
            "--device",
            device,
        ]
    else:
        output = checkpoint_dir / "model_last.pt"
        cellpose_root = paths["data"] / "cellpose3d"
        command = [
            python,
            "adaptive_methods/cellpose3d/scripts/quick_finetune_cellpose3d.py",
            "--data-root",
            str(cellpose_root),
            "--train-list",
            str(cellpose_root / "mouse_mTmG_train.csv"),
            "--val-list",
            "",
            "--pretrained",
            str(REPO_ROOT / "adaptive_methods/cellpose3d/epoch=999.ckpt"),
            "--output",
            str(output),
            "--patch-size",
            "64",
            "96",
            "96",
            "--batch-size",
            "1",
            "--steps",
            "80",
            "--learning-rate",
            "1e-4",
            "--samples-per-epoch",
            "10",
            "--seed",
            "1024",
            "--device",
            device,
        ]
    if output.exists() and not force:
        print(f"Skip existing checkpoint: {output}")
        return
    _run(command)


def _infer_membrane(train_id: str, method: str, python: str, device: str, force: bool) -> None:
    paths = _paths(train_id)
    checkpoint = paths["checkpoint"] / method / "model_last.pth"
    method_root = paths["output"] / method / "ArabidopsisEmb"
    segmemb_dir = method_root / "SegMemb"
    test_ids = [sample for sample in SAMPLE_IDS if sample != train_id]
    command = [
        python,
        "infer_arabidopsis_membrane_oneshot.py",
        "--method",
        method,
        "--checkpoint",
        str(checkpoint),
        "--ids",
        ",".join(SAMPLE_IDS),
        "--output-dir",
        str(segmemb_dir),
        "--overlap",
        "0.25",
        "--sw-batch-size",
        "1",
        "--device",
        device,
    ]
    if force:
        command.append("--force")
    _run(command)

    postprocess = [
        python,
        "postprocess_arabidopsis_membrane_oneshot.py",
        "--train-id",
        train_id,
        "--test-ids",
        ",".join(test_ids),
        "--segmemb-dir",
        str(segmemb_dir),
        "--output-dir",
        str(method_root / "SegCell"),
        "--calibration-csv",
        str(method_root / "postprocess_calibration.csv"),
    ]
    if force:
        postprocess.append("--force")
    _run(postprocess)


def _infer_cellpose(train_id: str, python: str, device: str, force: bool) -> None:
    paths = _paths(train_id)
    command = [
        python,
        "run_arabidopsis_cellpose_oneshot.py",
        "--run-root",
        str(paths["data"] / "run_dataset_holdout_normalized"),
        "--checkpoint",
        str(paths["checkpoint"] / "cellpose3d/model_last.pt"),
        "--output-root",
        str(paths["output"] / "cellpose3d"),
        "--device",
        device,
    ]
    if force:
        command.append("--force")
    _run(command)


def _write_manifest(folds: list[str], methods: list[str]) -> None:
    rows = []
    for train_id in folds:
        for method in methods:
            for test_id in SAMPLE_IDS:
                if test_id == train_id:
                    continue
                pred = (
                    _paths(train_id)["output"]
                    / method
                    / "ArabidopsisEmb/SegCell"
                    / f"ArabidopsisEmb_{test_id}_segCell.nii.gz"
                )
                rows.append(
                    {
                        "train_id": train_id,
                        "test_id": test_id,
                        "method": method,
                        "prediction": str(pred),
                        "ground_truth": str(GT_DIR / f"ArabidopsisEmb_{test_id}_segCell.nii.gz"),
                    }
                )
    manifest = OUTPUT_ROOT / "experiment_manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote manifest: {manifest}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Arabidopsis four-fold one-shot experiment.")
    parser.add_argument(
        "--stage",
        choices=("all", "prepare", "train", "infer", "evaluate"),
        default="all",
    )
    parser.add_argument("--folds", default=",".join(SAMPLE_IDS))
    parser.add_argument("--models", default=",".join(METHODS))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    folds = _parse_list(args.folds, SAMPLE_IDS)
    methods = _parse_list(args.models, METHODS)
    if args.stage in ("all", "prepare"):
        for train_id in folds:
            _prepare(train_id, args.python, args.force)
    if args.stage in ("all", "train"):
        for train_id in folds:
            for method in methods:
                _train(train_id, method, args.python, args.device, args.force)
    if args.stage in ("all", "infer"):
        for train_id in folds:
            for method in methods:
                if method == "cellpose3d":
                    _infer_cellpose(train_id, args.python, args.device, args.force)
                else:
                    _infer_membrane(train_id, method, args.python, args.device, args.force)
    _write_manifest(folds, methods)
    if args.stage in ("all", "evaluate"):
        if set(folds) != set(SAMPLE_IDS) or set(methods) != set(METHODS):
            raise ValueError("Unified evaluation requires all four folds and all three methods.")
        _run([args.python, "evaluate_arabidopsis_oneshot.py", "--experiment-root", str(OUTPUT_ROOT)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
