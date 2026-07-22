#!/usr/bin/env python3
"""Evaluate RNAi SwinUNETR 4D checkpoints on their own fine-tuning data."""

from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import pandas as pd

import benchmark_rnai_segcell as benchmark
import benchmark_rnai_swinunetr4d_finetune as heldout


ROOT = Path(__file__).resolve().parent
EMBRYO = benchmark.EMBRYO
PROTOCOLS = (
    ("train_082", (82,), "SwinUNETR_4D_FT_082_TRAIN_EVAL"),
    ("train_082_116", (82, 116), "SwinUNETR_4D_FT_082_116_TRAIN_EVAL"),
    (
        "train_082_116_124",
        (82, 116, 124),
        "SwinUNETR_4D_FT_082_116_124_TRAIN_EVAL",
    ),
    (
        "train_082_116_124_153",
        (82, 116, 124, 153),
        "SwinUNETR_4D_FT_082_116_124_153_TRAIN_EVAL",
    ),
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
    for protocol, train_timepoints, prediction_dir in PROTOCOLS:
        encoded_timepoints = "|".join(f"{value:03d}" for value in train_timepoints)
        for timepoint in train_timepoints:
            paths = {
                "SwinUNETR_4D_finetuned": prediction_path(prediction_dir, timepoint),
                "SwinUNETR_4D_original": prediction_path(
                    "SwinUNETR_4D_Input", timepoint
                ),
                "DMFNet": prediction_path("DMFNet", timepoint),
            }
            missing = [str(path) for path in paths.values() if not path.is_file()]
            if timepoint not in gt_files:
                missing.append(f"GT t{timepoint:03d}")
            if missing:
                raise FileNotFoundError("Missing evaluation inputs: " + ", ".join(missing))
            jobs.append(
                {
                    "protocol": protocol,
                    "train_timepoints": encoded_timepoints,
                    "test_timepoints": encoded_timepoints,
                    "n_train": len(train_timepoints),
                    "n_test": len(train_timepoints),
                    "embryo": EMBRYO,
                    "timepoint": timepoint,
                    "gt": str(gt_files[timepoint]),
                    **{model: str(path) for model, path in paths.items()},
                }
            )
    return jobs


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    return (
        metrics.groupby(
            [
                "protocol",
                "train_timepoints",
                "n_train",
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


def comparison_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for protocol, _, _ in PROTOCOLS:
        current = summary[summary["protocol"] == protocol].set_index(
            "evaluation_model"
        )
        fine_tuned = current.loc["SwinUNETR_4D_finetuned"]
        original = current.loc["SwinUNETR_4D_original"]
        dmfnet = current.loc["DMFNet"]
        row = {
            "protocol": protocol,
            "training_timepoints": fine_tuned["train_timepoints"],
            "n_training_timepoints": int(fine_tuned["n_train"]),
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
        "# RNAi SwinUNETR 4D training-set resubstitution evaluation",
        "",
        "Each checkpoint is evaluated on the same timepoints used to fine-tune it.",
        "These are training/resubstitution metrics, not held-out validation metrics.",
        "They measure fit to seen annotations and are expected to be optimistic.",
        "Original SwinUNETR 4D and DMFNet are evaluated on the identical timepoint subset.",
        "Metrics use the same Hungarian GT-cell macro convention as `benchmark_rnai_segcell.py`.",
    ]
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(output_dir: Path, workers: int) -> None:
    jobs = build_jobs()
    print(f"Evaluating {len(jobs)} training protocol-timepoint jobs", flush=True)
    time_records = []
    cell_records = []
    context = mp.get_context("spawn")
    with context.Pool(workers, maxtasksperchild=1) as pool:
        for index, (time_rows, cell_rows) in enumerate(
            pool.imap_unordered(heldout.evaluate_job, jobs), start=1
        ):
            time_records.extend(time_rows)
            cell_records.extend(cell_rows)
            print(f"Completed {index}/{len(jobs)}", flush=True)

    metrics = pd.DataFrame(time_records).sort_values(
        ["n_train", "timepoint", "evaluation_model"]
    )
    cell_metrics = pd.DataFrame(cell_records).sort_values(
        ["n_train", "timepoint", "evaluation_model", "gt_cell_label"]
    )
    expected_rows = len(jobs) * len(heldout.EVALUATION_MODELS)
    if len(metrics) != expected_rows or metrics.duplicated(
        ["protocol", "timepoint", "evaluation_model"]
    ).any():
        raise RuntimeError(f"Invalid metric row count: {len(metrics)}")
    required = [
        "dice_score",
        "iou",
        "hausdorff_distance_voxels",
        "hausdorff95_distance_voxels",
    ]
    if metrics[required].isna().any().any():
        raise RuntimeError("NaN found in training-set evaluation")

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "all_metrics.csv", index=False)
    cell_metrics.to_csv(output_dir / "all_cell_metrics.csv", index=False)
    summary = summarize(metrics)
    summary.to_csv(output_dir / "protocol_summary.csv", index=False)
    comparison = comparison_table(summary)
    comparison.to_csv(output_dir / "finetuned_vs_dmfnet.csv", index=False)
    write_readme(output_dir)
    print(comparison.to_string(index=False), flush=True)
    print(f"Training-set evaluation complete: {output_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="OutputData/RNAi_output/benchmarking_swinunetr4d_train_eval",
    )
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    run(output_dir.resolve(), args.workers)


if __name__ == "__main__":
    main()
