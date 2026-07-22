#!/usr/bin/env python3
"""Compare all-five RNAi fine-tuning checkpoints across saved epochs."""

from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import pandas as pd

import benchmark_rnai_segcell as benchmark
import benchmark_rnai_swinunetr4d_finetune as shared
import benchmark_rnai_swinunetr4d_train_eval as train_eval


ROOT = Path(__file__).resolve().parent
EMBRYO = benchmark.EMBRYO
TIMEPOINTS = (82, 116, 124, 153, 173)
PROTOCOLS = (
    ("all5_epoch10", "SwinUNETR_4D_FT_ALL5_EPOCH10"),
    ("all5_epoch20", "SwinUNETR_4D_FT_ALL5_EPOCH20"),
    ("all5_epoch40", "SwinUNETR_4D_FT_ALL5_EPOCH40"),
    ("all5_epoch60", "SwinUNETR_4D_FT_ALL5_EPOCH60"),
    ("all5_epoch80", "SwinUNETR_4D_FT_ALL5_EPOCH80"),
    ("all5_epoch100", "SwinUNETR_4D_FT_ALL5_EPOCH100"),
    ("all5_aligned_epoch100", "SwinUNETR_4D_FT_ALL5_ALIGNED_EPOCH100"),
    ("all5_aligned_epoch120", "SwinUNETR_4D_FT_ALL5_ALIGNED_EPOCH120"),
    ("all5_aligned_epoch140", "SwinUNETR_4D_FT_ALL5_ALIGNED_EPOCH140"),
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


def build_jobs(dmfnet_folder: str) -> list[dict[str, object]]:
    gt_files = benchmark.index_files(
        ROOT / "DataSource/TrainingandEvaluation/evaluationRNAiembryos"
    )
    encoded_timepoints = "|".join(f"{value:03d}" for value in TIMEPOINTS)
    jobs = []
    for protocol, prediction_dir in PROTOCOLS:
        for timepoint in TIMEPOINTS:
            paths = {
                "SwinUNETR_4D_finetuned": prediction_path(prediction_dir, timepoint),
                "SwinUNETR_4D_original": prediction_path(
                    "SwinUNETR_4D_Input", timepoint
                ),
                "DMFNet": prediction_path(dmfnet_folder, timepoint),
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
                    "n_train": len(TIMEPOINTS),
                    "n_test": len(TIMEPOINTS),
                    "embryo": EMBRYO,
                    "timepoint": timepoint,
                    "gt": str(gt_files[timepoint]),
                    **{model: str(path) for model, path in paths.items()},
                }
            )
    return jobs


def compare(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for protocol, _ in PROTOCOLS:
        current = summary[summary["protocol"] == protocol].set_index(
            "evaluation_model"
        )
        fine_tuned = current.loc["SwinUNETR_4D_finetuned"]
        original = current.loc["SwinUNETR_4D_original"]
        dmfnet = current.loc["DMFNet"]
        row = {
            "protocol": protocol,
            "epochs": int(protocol.rsplit("epoch", 1)[1]),
            "inference_grid_aligned": "aligned" in protocol,
            "timepoints": fine_tuned["train_timepoints"],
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


def write_readme(output_dir: Path, dmfnet_folder: str) -> None:
    lines = [
        "# RNAi all-five fine-tuning: saved epoch comparison",
        "",
        "All five annotated timepoints are used for both fine-tuning and evaluation.",
        "This is training-set resubstitution, not held-out validation.",
        "Epochs 10 and 20 start from the original SwinUNETR_4D_Input checkpoint; later epochs resume from epoch 20.",
        "All parameters are trainable. The resumed optimizer uses AdamW with learning rate 5e-5.",
        "Aligned checkpoints resume from epoch 80 with learning rate 1e-5, no intensity/flip augmentation, and train at the 256x384x224 inference grid.",
        "Each epoch samples one 128^3 patch from each of the five annotated timepoints.",
        f"DMFNet comparison folder: OutputData/RNAi_output/{dmfnet_folder}.",
        "DMFNet is not fine-tuned; its existing SegCell files are used as the fixed comparison.",
        "Metrics use the CTransformer Hungarian GT-cell macro convention.",
    ]
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(output_dir: Path, workers: int, dmfnet_folder: str = "DMFNet") -> None:
    jobs = build_jobs(dmfnet_folder)
    print(f"Evaluating {len(jobs)} epoch-timepoint jobs", flush=True)
    time_records = []
    cell_records = []
    context = mp.get_context("spawn")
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
        raise RuntimeError("NaN found in epoch comparison")

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "all_metrics.csv", index=False)
    cell_metrics.to_csv(output_dir / "all_cell_metrics.csv", index=False)
    summary = train_eval.summarize(metrics)
    summary.to_csv(output_dir / "protocol_summary.csv", index=False)
    comparison = compare(summary)
    comparison.to_csv(output_dir / "finetuned_vs_dmfnet.csv", index=False)
    write_readme(output_dir, dmfnet_folder)
    print(comparison.to_string(index=False), flush=True)
    print(f"Epoch comparison complete: {output_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="OutputData/RNAi_output/benchmarking_swinunetr4d_all5_epochs",
    )
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--dmfnet-folder", default="DMFNet")
    args = parser.parse_args()
    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    run(output_dir.resolve(), args.workers, args.dmfnet_folder)


if __name__ == "__main__":
    main()
