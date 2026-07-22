#!/usr/bin/env python3
"""Evaluate early-timepoint RNAi SwinUNETR 4D fine-tuning protocols."""

from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import find_objects

import benchmark_rnai_segcell as benchmark


ROOT = Path(__file__).resolve().parent
EMBRYO = benchmark.EMBRYO
EVALUATION_MODELS = (
    "SwinUNETR_4D_finetuned",
    "SwinUNETR_4D_original",
    "DMFNet",
)
PROTOCOLS = (
    {
        "protocol": "train_082",
        "train_timepoints": (82,),
        "test_timepoints": (116, 124, 153, 173),
        "prediction_dir": "SwinUNETR_4D_FT_082",
    },
    {
        "protocol": "train_082_116",
        "train_timepoints": (82, 116),
        "test_timepoints": (124, 153, 173),
        "prediction_dir": "SwinUNETR_4D_FT_082_116",
    },
    {
        "protocol": "train_082_116_124",
        "train_timepoints": (82, 116, 124),
        "test_timepoints": (153, 173),
        "prediction_dir": "SwinUNETR_4D_FT_082_116_124",
    },
    {
        "protocol": "train_082_116_124_153",
        "train_timepoints": (82, 116, 124, 153),
        "test_timepoints": (173,),
        "prediction_dir": "SwinUNETR_4D_FT_082_116_124_153",
    },
)


def prediction_path(folder: str, timepoint: int) -> Path:
    return (
        ROOT
        / "OutputData/RNAi_output"
        / folder
        / EMBRYO
        / "SegCell"
        / f"{EMBRYO}_{timepoint:03d}_segCell.nii.gz"
    )


def build_jobs() -> list[dict[str, object]]:
    gt_files = benchmark.index_files(
        ROOT / "DataSource/TrainingandEvaluation/evaluationRNAiembryos"
    )
    jobs = []
    for protocol in PROTOCOLS:
        for timepoint in protocol["test_timepoints"]:
            paths = {
                "SwinUNETR_4D_finetuned": prediction_path(
                    str(protocol["prediction_dir"]), timepoint
                ),
                "SwinUNETR_4D_original": prediction_path(
                    "SwinUNETR_4D_Input", timepoint
                ),
                "DMFNet": prediction_path("DMFNet", timepoint),
            }
            missing = [str(path) for path in paths.values() if not path.is_file()]
            if timepoint not in gt_files:
                missing.append(f"GT t{timepoint:03d}")
            if missing:
                raise FileNotFoundError("Missing benchmark inputs: " + ", ".join(missing))
            jobs.append(
                {
                    "protocol": protocol["protocol"],
                    "train_timepoints": "|".join(
                        f"{value:03d}" for value in protocol["train_timepoints"]
                    ),
                    "test_timepoints": "|".join(
                        f"{value:03d}" for value in protocol["test_timepoints"]
                    ),
                    "n_train": len(protocol["train_timepoints"]),
                    "n_test": len(protocol["test_timepoints"]),
                    "embryo": EMBRYO,
                    "timepoint": timepoint,
                    "gt": str(gt_files[timepoint]),
                    **{model: str(path) for model, path in paths.items()},
                }
            )
    return jobs


def evaluate_job(
    job: dict[str, object],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    gt = np.asanyarray(nib.load(str(job["gt"])).dataobj)
    gt_labels, gt_counts = benchmark.foreground_labels_and_counts(gt)
    gt_compact = benchmark.compact_downsample(gt, gt_labels)
    gt_slices = find_objects(gt_compact, max_label=len(gt_labels))
    metadata = {
        "protocol": job["protocol"],
        "train_timepoints": job["train_timepoints"],
        "test_timepoints": job["test_timepoints"],
        "n_train": job["n_train"],
        "n_test": job["n_test"],
    }
    time_records = []
    cell_records = []
    for model in EVALUATION_MODELS:
        time_record, records = benchmark.evaluate_prediction(
            job, model, gt, gt_labels, gt_counts, gt_compact, gt_slices
        )
        time_records.append({**metadata, "evaluation_model": model, **time_record})
        cell_records.extend(
            {**metadata, "evaluation_model": model, **record} for record in records
        )
    return time_records, cell_records


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    return (
        metrics.groupby(
            [
                "protocol",
                "train_timepoints",
                "test_timepoints",
                "n_train",
                "n_test",
                "evaluation_model",
            ],
            sort=False,
        )
        .agg(
            evaluated_timepoints=("timepoint", "size"),
            mean_dice=("dice_score", "mean"),
            mean_iou=("iou", "mean"),
            mean_hausdorff=("hausdorff_distance_voxels", "mean"),
            mean_hd95=("hausdorff95_distance_voxels", "mean"),
            mean_matched_fraction=("matched_fraction", "mean"),
        )
        .reset_index()
    )


def compare_with_dmfnet(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for protocol in (item["protocol"] for item in PROTOCOLS):
        protocol_rows = summary[summary["protocol"] == protocol].set_index(
            "evaluation_model"
        )
        fine_tuned = protocol_rows.loc["SwinUNETR_4D_finetuned"]
        original = protocol_rows.loc["SwinUNETR_4D_original"]
        dmfnet = protocol_rows.loc["DMFNet"]
        row = {
            "protocol": protocol,
            "train_timepoints": fine_tuned["train_timepoints"],
            "test_timepoints": fine_tuned["test_timepoints"],
            "n_train": int(fine_tuned["n_train"]),
            "n_test": int(fine_tuned["n_test"]),
            "finetuned_dice": fine_tuned["mean_dice"],
            "original_dice": original["mean_dice"],
            "dmfnet_dice": dmfnet["mean_dice"],
            "dice_gain_vs_original": fine_tuned["mean_dice"] - original["mean_dice"],
            "dice_margin_vs_dmfnet": fine_tuned["mean_dice"] - dmfnet["mean_dice"],
            "finetuned_iou": fine_tuned["mean_iou"],
            "original_iou": original["mean_iou"],
            "dmfnet_iou": dmfnet["mean_iou"],
            "iou_gain_vs_original": fine_tuned["mean_iou"] - original["mean_iou"],
            "iou_margin_vs_dmfnet": fine_tuned["mean_iou"] - dmfnet["mean_iou"],
            "finetuned_hausdorff": fine_tuned["mean_hausdorff"],
            "original_hausdorff": original["mean_hausdorff"],
            "dmfnet_hausdorff": dmfnet["mean_hausdorff"],
            "hausdorff_gain_vs_original": original["mean_hausdorff"]
            - fine_tuned["mean_hausdorff"],
            "hausdorff_margin_vs_dmfnet": dmfnet["mean_hausdorff"]
            - fine_tuned["mean_hausdorff"],
            "finetuned_hd95": fine_tuned["mean_hd95"],
            "original_hd95": original["mean_hd95"],
            "dmfnet_hd95": dmfnet["mean_hd95"],
            "hd95_gain_vs_original": original["mean_hd95"] - fine_tuned["mean_hd95"],
            "hd95_margin_vs_dmfnet": dmfnet["mean_hd95"] - fine_tuned["mean_hd95"],
        }
        row["beats_dmfnet_all_metrics"] = bool(
            row["dice_margin_vs_dmfnet"] > 0
            and row["iou_margin_vs_dmfnet"] > 0
            and row["hausdorff_margin_vs_dmfnet"] > 0
            and row["hd95_margin_vs_dmfnet"] > 0
        )
        rows.append(row)
    return pd.DataFrame(rows)


def write_readme(output_dir: Path) -> None:
    lines = [
        "# RNAi SwinUNETR 4D fine-tuning benchmark",
        "",
        "Protocols use only an early prefix of the five annotated timepoints:",
        "",
        "- train 082; test 116, 124, 153, 173",
        "- train 082, 116; test 124, 153, 173",
        "- train 082, 116, 124; test 153, 173",
        "- train 082, 116, 124, 153; test 173",
        "",
        "Each annotated training timepoint receives 120 random 128^3 patch updates.",
        "Every protocol starts independently from `ckpts/SwinUNETR_4D_Input/model_last.pth`.",
        "Only the center output is supervised with an EDT6 target reconstructed from the SegCell boundary.",
        "Evaluation uses the same Hungarian GT-cell macro metrics as `benchmark_rnai_segcell.py`.",
        "Each protocol is compared with original SwinUNETR 4D and DMFNet on exactly its own held-out timepoints.",
    ]
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(output_dir: Path, workers: int) -> None:
    jobs = build_jobs()
    print(f"Evaluating {len(jobs)} protocol-timepoint jobs", flush=True)
    time_records = []
    cell_records = []
    context = mp.get_context("spawn")
    with context.Pool(workers, maxtasksperchild=1) as pool:
        for index, (time_rows, cell_rows) in enumerate(
            pool.imap_unordered(evaluate_job, jobs), start=1
        ):
            time_records.extend(time_rows)
            cell_records.extend(cell_rows)
            print(f"Completed {index}/{len(jobs)}", flush=True)

    time_metrics = pd.DataFrame(time_records).sort_values(
        ["n_train", "timepoint", "evaluation_model"]
    )
    cell_metrics = pd.DataFrame(cell_records).sort_values(
        ["n_train", "timepoint", "evaluation_model", "gt_cell_label"]
    )
    expected_rows = len(jobs) * len(EVALUATION_MODELS)
    if len(time_metrics) != expected_rows or time_metrics.duplicated(
        ["protocol", "timepoint", "evaluation_model"]
    ).any():
        raise RuntimeError(f"Invalid benchmark row count: {len(time_metrics)}")
    required = ["dice_score", "iou", "hausdorff_distance_voxels"]
    if time_metrics[required].isna().any().any():
        raise RuntimeError("NaN found in required fine-tuning metrics")

    output_dir.mkdir(parents=True, exist_ok=True)
    time_metrics.to_csv(output_dir / "all_metrics.csv", index=False)
    cell_metrics.to_csv(output_dir / "all_cell_metrics.csv", index=False)
    summary = summarize(time_metrics)
    summary.to_csv(output_dir / "protocol_summary.csv", index=False)
    comparison = compare_with_dmfnet(summary)
    comparison.to_csv(output_dir / "finetuned_vs_dmfnet.csv", index=False)
    write_readme(output_dir)
    print(comparison.to_string(index=False), flush=True)
    print(f"Fine-tuning benchmark complete: {output_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="OutputData/RNAi_output/benchmarking_swinunetr4d_finetune",
    )
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    run(output_dir.resolve(), args.workers)


if __name__ == "__main__":
    main()
