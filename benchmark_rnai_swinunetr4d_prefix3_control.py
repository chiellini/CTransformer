#!/usr/bin/env python3
"""Compare frozen-encoder and full prefix-3 RNAi fine-tuning."""

from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import pandas as pd

import benchmark_rnai_segcell as benchmark
import benchmark_rnai_swinunetr4d_finetune as shared


ROOT = Path(__file__).resolve().parent
EMBRYO = benchmark.EMBRYO
TRAIN_TIMEPOINTS = (82, 116, 124)
TEST_TIMEPOINTS = (153, 173)
EPOCHS = (10, 20, 40, 80)
STRATEGIES = ("frozen", "full")


def prediction_path(folder: str, timepoint: int) -> Path:
    return (
        ROOT
        / "OutputData/RNAi_output"
        / folder
        / EMBRYO
        / "SegCell"
        / f"{EMBRYO}_{timepoint:03d}_segCell.nii.gz"
    )


def protocols() -> list[dict[str, object]]:
    return [
        {
            "protocol": f"prefix3_{strategy}_epoch{epoch}",
            "strategy": strategy,
            "epochs": epoch,
            "prediction_dir": (
                f"SwinUNETR_4D_PREFIX3_{strategy.upper()}_EPOCH{epoch}"
            ),
        }
        for strategy in STRATEGIES
        for epoch in EPOCHS
    ]


def build_jobs() -> list[dict[str, object]]:
    gt_files = benchmark.index_files(
        ROOT / "DataSource/TrainingandEvaluation/evaluationRNAiembryos"
    )
    train_text = "|".join(f"{value:03d}" for value in TRAIN_TIMEPOINTS)
    test_text = "|".join(f"{value:03d}" for value in TEST_TIMEPOINTS)
    jobs = []
    for protocol in protocols():
        for timepoint in TEST_TIMEPOINTS:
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
                raise FileNotFoundError("Missing evaluation inputs: " + ", ".join(missing))
            jobs.append(
                {
                    "protocol": protocol["protocol"],
                    "train_timepoints": train_text,
                    "test_timepoints": test_text,
                    "n_train": len(TRAIN_TIMEPOINTS),
                    "n_test": len(TEST_TIMEPOINTS),
                    "embryo": EMBRYO,
                    "timepoint": timepoint,
                    "gt": str(gt_files[timepoint]),
                    **{model: str(path) for model, path in paths.items()},
                }
            )
    return jobs


def compare(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for protocol in protocols():
        current = summary[summary["protocol"] == protocol["protocol"]].set_index(
            "evaluation_model"
        )
        fine_tuned = current.loc["SwinUNETR_4D_finetuned"]
        original = current.loc["SwinUNETR_4D_original"]
        dmfnet = current.loc["DMFNet"]
        rows.append(
            {
                "protocol": protocol["protocol"],
                "strategy": protocol["strategy"],
                "encoder_frozen": protocol["strategy"] == "frozen",
                "epochs": protocol["epochs"],
                "train_timepoints": fine_tuned["train_timepoints"],
                "test_timepoints": fine_tuned["test_timepoints"],
                "finetuned_dice": fine_tuned["mean_dice"],
                "original_dice": original["mean_dice"],
                "dmfnet_dice": dmfnet["mean_dice"],
                "dice_gain_vs_original": (
                    fine_tuned["mean_dice"] - original["mean_dice"]
                ),
                "dice_margin_vs_dmfnet": (
                    fine_tuned["mean_dice"] - dmfnet["mean_dice"]
                ),
                "finetuned_iou": fine_tuned["mean_iou"],
                "original_iou": original["mean_iou"],
                "dmfnet_iou": dmfnet["mean_iou"],
                "finetuned_hausdorff": fine_tuned["mean_hausdorff"],
                "original_hausdorff": original["mean_hausdorff"],
                "dmfnet_hausdorff": dmfnet["mean_hausdorff"],
                "finetuned_hd95": fine_tuned["mean_hd95"],
                "original_hd95": original["mean_hd95"],
                "dmfnet_hd95": dmfnet["mean_hd95"],
            }
        )
    return pd.DataFrame(rows).sort_values(["strategy", "epochs"])


def write_readme(output_dir: Path) -> None:
    lines = [
        "# RNAi prefix-3 controlled fine-tuning",
        "",
        "Training timepoints: 082, 116, 124.",
        "Held-out test timepoints: 153, 173.",
        "Frozen and full strategies share the original checkpoint, seed 4096,",
        "learning rate 5e-5, weight decay 1e-5, augmentation, and patch schedule.",
        "Frozen trains decoder/output modules; full trains all model parameters.",
        "DMFNet uses the fixed two-channel CShaper++ SegCell results.",
        "Metrics use Hungarian GT-cell matching and GT-cell macro averages.",
    ]
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(output_dir: Path, workers: int) -> None:
    jobs = build_jobs()
    time_records = []
    cell_records = []
    context = mp.get_context("spawn")
    print(f"Evaluating {len(jobs)} protocol-timepoint jobs", flush=True)
    with context.Pool(workers, maxtasksperchild=1) as pool:
        for index, (time_rows, cell_rows) in enumerate(
            pool.imap_unordered(shared.evaluate_job, jobs), start=1
        ):
            time_records.extend(time_rows)
            cell_records.extend(cell_rows)
            print(f"Completed {index}/{len(jobs)}", flush=True)

    metrics = pd.DataFrame(time_records).sort_values(
        ["protocol", "timepoint", "evaluation_model"]
    )
    cell_metrics = pd.DataFrame(cell_records).sort_values(
        ["protocol", "timepoint", "evaluation_model", "gt_cell_label"]
    )
    expected_rows = len(jobs) * len(shared.EVALUATION_MODELS)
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
        raise RuntimeError("NaN found in controlled comparison")

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "all_metrics.csv", index=False)
    cell_metrics.to_csv(output_dir / "all_cell_metrics.csv", index=False)
    summary = shared.summarize(metrics)
    summary.to_csv(output_dir / "protocol_summary.csv", index=False)
    comparison = compare(summary)
    comparison.to_csv(output_dir / "strategy_comparison.csv", index=False)
    write_readme(output_dir)
    print(comparison.to_string(index=False), flush=True)
    print(f"Controlled comparison complete: {output_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="OutputData/RNAi_output/benchmarking_swinunetr4d_prefix3_control",
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    run(output_dir.resolve(), args.workers)


if __name__ == "__main__":
    main()
