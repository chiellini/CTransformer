#!/usr/bin/env python3
"""Generate mouse-only supplementary figures and tables.

This script reads the cross-organism evaluation CSVs but filters to Mouse_mTmG
only. It does not include Arabidopsis/plant results.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


REPO_ROOT = Path(__file__).resolve().parent
DATA_ROOT = REPO_ROOT / "DataSource" / "Other Oganism Datasets"
EVAL_DIR = DATA_ROOT / "Evaluation_Results"
DEFAULT_INPUT = EVAL_DIR / "cross_organism_results_long.csv"
DEFAULT_OUTPUT = EVAL_DIR / "mouse_supplementary"
MOUSE_RAW_DIR = DATA_ROOT / "Mouse_mTmG_RunDataset" / "mTmGEmb" / "RawMemb"

FULL_METHOD = "CTransformer_sTUNETr_zero_shot_mouse_full_watershed"
FAST_METHOD = "CTransformer_sTUNETr_zero_shot_mouse_predcell"
SEGMEMB_METHOD = "CTransformer_sTUNETr_zero_shot_mouse"
GT_METHOD = "official_mouse_segmentation_tif"

METHOD_LABELS = {
    FULL_METHOD: "CTransformer full watershed",
    FAST_METHOD: "CTransformer fast watershed fallback",
    SEGMEMB_METHOD: "CTransformer SegMemb",
    GT_METHOD: "Official mouse GT",
}
SHORT_METHOD_LABELS = {
    FULL_METHOD: "Full watershed",
    FAST_METHOD: "Fast fallback",
    SEGMEMB_METHOD: "SegMemb",
    GT_METHOD: "GT",
}
SEG_CELL_METRICS = [
    "dice",
    "jaccard",
    "pred_cell_count",
    "gt_cell_count",
    "cell_count_diff",
    "pred_foreground_voxels",
    "gt_foreground_voxels",
]
SEGMEMB_METRICS = [
    "dice_boundary",
    "jaccard_boundary",
    "dice_boundary_dilated1",
    "jaccard_boundary_dilated1",
    "pred_mean",
    "pred_foreground_voxels_boundary",
]
METRIC_LABELS = {
    "dice": "Foreground Dice",
    "jaccard": "Foreground Jaccard",
    "pred_cell_count": "Predicted cell count",
    "gt_cell_count": "GT cell count",
    "cell_count_diff": "Cell count difference (Pred - GT)",
    "pred_foreground_voxels": "Predicted foreground voxels",
    "gt_foreground_voxels": "GT foreground voxels",
    "dice_boundary": "Boundary Dice",
    "jaccard_boundary": "Boundary Jaccard",
    "dice_boundary_dilated1": "Dilated-boundary Dice (1 voxel)",
    "jaccard_boundary_dilated1": "Dilated-boundary Jaccard (1 voxel)",
    "pred_mean": "SegMemb intensity mean",
    "pred_foreground_voxels_boundary": "SegMemb foreground voxels (> threshold)",
}


def timepoint_number(value: object) -> int:
    if pd.isna(value):
        return -1
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return int(text)


def fmt_float(value: float, decimals: int = 4) -> str:
    if pd.isna(value):
        return "NA"
    value = float(value)
    if abs(value) >= 1000:
        return f"{value:,.1f}"
    return f"{value:.{decimals}f}"


def load_mouse_results(input_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    df = df[(df["organism"] == "mouse") & (df["dataset"] == "Mouse_mTmG")].copy()
    df["numeric_value"] = pd.to_numeric(df["value"], errors="coerce")
    df["timepoint"] = df["timepoint_or_sample"].map(timepoint_number)
    df["timepoint_label"] = df["timepoint"].map(lambda x: f"{int(x):03d}")
    return df


def summarize(df: pd.DataFrame, methods: Sequence[str], metrics: Sequence[str], target: str) -> pd.DataFrame:
    sub = df[
        (df["method"].isin(methods))
        & (df["metric"].isin(metrics))
        & (df["target"] == target)
        & df["numeric_value"].notna()
    ].copy()
    summary = (
        sub.groupby(["method", "metric"], dropna=False)["numeric_value"]
        .agg(count="count", mean="mean", std="std", median="median", min="min", max="max")
        .reset_index()
    )
    method_order = {method: idx for idx, method in enumerate(methods)}
    metric_order = {metric: idx for idx, metric in enumerate(metrics)}
    summary["method_label"] = summary["method"].map(METHOD_LABELS)
    summary["metric_label"] = summary["metric"].map(METRIC_LABELS)
    summary["method_order"] = summary["method"].map(method_order)
    summary["metric_order"] = summary["metric"].map(metric_order)
    return summary.sort_values(["method_order", "metric_order"]).drop(columns=["method_order", "metric_order"])


def write_markdown_summary(summary: pd.DataFrame, path: Path, title: str) -> None:
    lines = [f"# {title}", "", "| Method | Metric | n | Mean ± SD | Median | Min | Max |", "|---|---:|---:|---:|---:|---:|---:|"]
    for _, row in summary.iterrows():
        mean_sd = f"{fmt_float(row['mean'])} ± {fmt_float(row['std'])}"
        lines.append(
            "| {method} | {metric} | {count:d} | {mean_sd} | {median} | {min_v} | {max_v} |".format(
                method=row["method_label"],
                metric=row["metric_label"],
                count=int(row["count"]),
                mean_sd=mean_sd,
                median=fmt_float(row["median"]),
                min_v=fmt_float(row["min"]),
                max_v=fmt_float(row["max"]),
            )
        )
    path.write_text("\n".join(lines) + "\n")


def per_timepoint_table(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[
        (df["method"].isin([FULL_METHOD, FAST_METHOD]))
        & (df["target"] == "seg_cell")
        & (df["metric"].isin(SEG_CELL_METRICS))
    ].copy()
    pivot = sub.pivot_table(
        index=["timepoint", "timepoint_label"],
        columns=["method", "metric"],
        values="numeric_value",
        aggfunc="first",
    )
    pivot.columns = [f"{SHORT_METHOD_LABELS[method].lower().replace(' ', '_')}_{metric}" for method, metric in pivot.columns]
    pivot = pivot.reset_index().sort_values("timepoint")
    return pivot


def metric_values(df: pd.DataFrame, method: str, metric: str) -> pd.DataFrame:
    return (
        df[
            (df["method"] == method)
            & (df["metric"] == metric)
            & (df["target"] == "seg_cell")
            & df["numeric_value"].notna()
        ][["timepoint", "timepoint_label", "numeric_value"]]
        .sort_values("timepoint")
        .copy()
    )


def save_figure(fig: plt.Figure, output_base: Path) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_metric_distributions(df: pd.DataFrame, output_dir: Path) -> None:
    colors = ["#4C78A8", "#F58518"]
    methods = [FULL_METHOD, FAST_METHOD]
    metrics = [("dice", "Foreground Dice"), ("jaccard", "Foreground Jaccard")]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), sharey=True)
    rng = np.random.default_rng(42)
    for ax, (metric, title) in zip(axes, metrics):
        values = [metric_values(df, method, metric)["numeric_value"].to_numpy(dtype=float) for method in methods]
        box = ax.boxplot(values, patch_artist=True, widths=0.55, showfliers=False)
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.35)
            patch.set_edgecolor(color)
        for element in ["whiskers", "caps", "medians"]:
            for item in box[element]:
                item.set_color("#333333")
        for idx, (vals, color) in enumerate(zip(values, colors), start=1):
            jitter = rng.normal(0, 0.045, size=len(vals))
            ax.scatter(np.full(len(vals), idx) + jitter, vals, s=11, alpha=0.55, color=color, edgecolors="none")
        ax.set_xticks([1, 2], ["Full\nwatershed", "Fast\nfallback"])
        ax.set_title(title)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.4)
    axes[0].set_ylabel("Score")
    fig.suptitle("Mouse mTmG SegCell performance across 117 time points", y=1.03)
    save_figure(fig, output_dir / "mouse_segcell_dice_jaccard_distribution")


def plot_full_watershed_timecourse(df: pd.DataFrame, output_dir: Path) -> None:
    dice = metric_values(df, FULL_METHOD, "dice")
    jaccard = metric_values(df, FULL_METHOD, "jaccard")
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    ax.plot(dice["timepoint"], dice["numeric_value"], color="#4C78A8", linewidth=1.8, label="Dice")
    ax.plot(jaccard["timepoint"], jaccard["numeric_value"], color="#54A24B", linewidth=1.8, label="Jaccard")
    ax.axhline(dice["numeric_value"].mean(), color="#4C78A8", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.axhline(jaccard["numeric_value"].mean(), color="#54A24B", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.set_xlabel("Mouse mTmG time point")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.set_title("Full watershed SegCell overlap over time")
    ax.grid(axis="both", linestyle="--", linewidth=0.5, alpha=0.35)
    ax.legend(frameon=False, ncol=2, loc="lower right")
    save_figure(fig, output_dir / "mouse_full_watershed_dice_jaccard_timecourse")


def plot_cell_count_timecourse(df: pd.DataFrame, output_dir: Path) -> None:
    pred = metric_values(df, FULL_METHOD, "pred_cell_count")
    gt = metric_values(df, FULL_METHOD, "gt_cell_count")
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    ax.plot(gt["timepoint"], gt["numeric_value"], color="#54A24B", linewidth=1.8, label="GT cell count")
    ax.plot(pred["timepoint"], pred["numeric_value"], color="#E45756", linewidth=1.8, label="Predicted cell count")
    ax.set_xlabel("Mouse mTmG time point")
    ax.set_ylabel("Cell count")
    ax.set_title("Full watershed predicted vs GT cell count")
    ax.grid(axis="both", linestyle="--", linewidth=0.5, alpha=0.35)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    save_figure(fig, output_dir / "mouse_full_watershed_cell_count_timecourse")


def normalize_plane(plane: np.ndarray) -> np.ndarray:
    plane = np.asarray(plane, dtype=np.float32)
    finite = plane[np.isfinite(plane)]
    if finite.size == 0:
        return np.zeros(plane.shape, dtype=np.float32)
    low, high = np.percentile(finite, [1, 99])
    if high <= low:
        return np.zeros(plane.shape, dtype=np.float32)
    return np.clip((plane - low) / (high - low), 0, 1)


def boundary2d(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    fg = labels > 0
    boundary = np.zeros(labels.shape, dtype=bool)
    for axis in range(2):
        s1 = [slice(None)] * 2
        s2 = [slice(None)] * 2
        s1[axis] = slice(1, None)
        s2[axis] = slice(None, -1)
        a = tuple(s1)
        b = tuple(s2)
        edge = (labels[a] != labels[b]) & (fg[a] | fg[b])
        boundary[a] |= edge
        boundary[b] |= edge
    return boundary


def overlay_rgba(mask: np.ndarray, color: Tuple[float, float, float], alpha: float) -> np.ndarray:
    rgba = np.zeros(mask.shape + (4,), dtype=np.float32)
    rgba[mask, 0] = color[0]
    rgba[mask, 1] = color[1]
    rgba[mask, 2] = color[2]
    rgba[mask, 3] = alpha
    return rgba


def load_nifti(path: Path) -> np.ndarray:
    return np.asanyarray(nib.load(str(path)).dataobj)


def rel_to_abs(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def select_representative_timepoints(df: pd.DataFrame) -> List[Tuple[str, int, float]]:
    dice = metric_values(df, FULL_METHOD, "dice")
    median = float(dice["numeric_value"].median())
    rows = [
        ("Lowest Dice", dice.loc[dice["numeric_value"].idxmin()]),
        ("Median Dice", dice.iloc[(dice["numeric_value"] - median).abs().argsort().iloc[0]]),
        ("Highest Dice", dice.loc[dice["numeric_value"].idxmax()]),
    ]
    selected: List[Tuple[str, int, float]] = []
    seen = set()
    for label, row in rows:
        tp = int(row["timepoint"])
        if tp in seen:
            continue
        seen.add(tp)
        selected.append((label, tp, float(row["numeric_value"])))
    return selected


def plot_representative_overlays(df: pd.DataFrame, output_dir: Path) -> None:
    selected = select_representative_timepoints(df)
    if not selected:
        return
    fig, axes = plt.subplots(1, len(selected), figsize=(4.2 * len(selected), 4.1))
    if len(selected) == 1:
        axes = [axes]

    for ax, (label, tp, dice_value) in zip(axes, selected):
        tp_label = f"{tp:03d}"
        row = df[
            (df["method"] == FULL_METHOD)
            & (df["metric"] == "dice")
            & (df["target"] == "seg_cell")
            & (df["timepoint"] == tp)
        ].iloc[0]
        pred_path = rel_to_abs(row["prediction_path"])
        gt_path = rel_to_abs(row["ground_truth_path"])
        raw_path = MOUSE_RAW_DIR / f"mTmGEmb_{tp_label}_rawMemb.nii.gz"
        raw = load_nifti(raw_path)
        gt = load_nifti(gt_path)
        pred = load_nifti(pred_path)
        combined_fg = np.logical_or(gt > 0, pred > 0)
        z = int(np.argmax(combined_fg.sum(axis=(1, 2))))
        raw_plane = normalize_plane(raw[z])
        gt_boundary = boundary2d(gt[z])
        pred_boundary = boundary2d(pred[z])
        ax.imshow(raw_plane, cmap="gray", interpolation="nearest")
        ax.imshow(overlay_rgba(gt_boundary, (0.1, 0.95, 0.1), 0.85), interpolation="nearest")
        ax.imshow(overlay_rgba(pred_boundary, (1.0, 0.0, 1.0), 0.78), interpolation="nearest")
        ax.set_title(f"{label}\nTP {tp_label}, z={z}, Dice={dice_value:.3f}", fontsize=10)
        ax.axis("off")
    legend = [
        Patch(facecolor=(0.1, 0.95, 0.1, 0.85), label="GT boundary"),
        Patch(facecolor=(1.0, 0.0, 1.0, 0.78), label="Predicted boundary"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Representative mouse mTmG full-watershed SegCell overlays", y=1.02)
    fig.subplots_adjust(bottom=0.16, wspace=0.05)
    save_figure(fig, output_dir / "mouse_representative_full_watershed_overlays")


def write_caption_file(output_dir: Path) -> None:
    text = """# Mouse mTmG supplementary outputs

This folder contains mouse-only supplementary tables and figures generated from `cross_organism_results_long.csv`. Arabidopsis/plant results are intentionally excluded.

## Tables

- `mouse_segcell_summary.csv` / `.md`: summary of Mouse mTmG SegCell metrics for full watershed and fast fallback post-processing.
- `mouse_segcell_per_timepoint.csv`: per-timepoint Mouse mTmG SegCell metrics.
- `mouse_segmemb_boundary_summary.csv` / `.md`: auxiliary SegMemb boundary sanity metrics derived from official GT label boundaries.

## Figures

- `mouse_segcell_dice_jaccard_distribution.png/.pdf`: Dice and Jaccard distributions across 117 time points.
- `mouse_full_watershed_dice_jaccard_timecourse.png/.pdf`: full-watershed Dice/Jaccard over time.
- `mouse_full_watershed_cell_count_timecourse.png/.pdf`: full-watershed predicted vs GT cell counts over time.
- `mouse_representative_full_watershed_overlays.png/.pdf`: representative lowest/median/highest Dice slice overlays; green = GT boundary, magenta = predicted boundary.

Suggested supplementary wording: CTransformer full watershed achieves strong Mouse mTmG foreground cell-region overlap, while predicted instance counts are higher than GT, indicating over-segmentation at the instance level.
"""
    (output_dir / "README.md").write_text(text)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate mouse-only supplementary figures and tables")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = load_mouse_results(args.input)

    segcell_summary = summarize(df, [FULL_METHOD, FAST_METHOD], SEG_CELL_METRICS, target="seg_cell")
    segcell_summary.to_csv(args.output_dir / "mouse_segcell_summary.csv", index=False)
    write_markdown_summary(segcell_summary, args.output_dir / "mouse_segcell_summary.md", "Mouse mTmG SegCell supplementary summary")

    per_tp = per_timepoint_table(df)
    per_tp.to_csv(args.output_dir / "mouse_segcell_per_timepoint.csv", index=False)

    segmemb_summary = summarize(df, [SEGMEMB_METHOD], SEGMEMB_METRICS, target="seg_memb")
    segmemb_summary.to_csv(args.output_dir / "mouse_segmemb_boundary_summary.csv", index=False)
    write_markdown_summary(segmemb_summary, args.output_dir / "mouse_segmemb_boundary_summary.md", "Mouse mTmG SegMemb boundary sanity summary")

    plot_metric_distributions(df, args.output_dir)
    plot_full_watershed_timecourse(df, args.output_dir)
    plot_cell_count_timecourse(df, args.output_dir)
    plot_representative_overlays(df, args.output_dir)
    write_caption_file(args.output_dir)

    print(f"Wrote mouse-only supplementary outputs to: {args.output_dir}")
    print("Tables:")
    for table in sorted(args.output_dir.glob("*.csv")):
        print(f"  {table}")
    print("Figures:")
    for fig in sorted(list(args.output_dir.glob("*.png")) + list(args.output_dir.glob("*.pdf"))):
        print(f"  {fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
