"""Benchmark summary and comparison utilities.

Generates multi-method comparison tables, plots, and LaTeX tables
for the Nature Methods revision.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .statistics import (
    TestResult,
    compare_all_pairs,
    paired_ttest,
    summarize_metrics,
    wilcoxon_test,
)


@dataclass
class MethodBenchmark:
    method_name: str
    dice_values: list[float] = field(default_factory=list)
    iou_values: list[float] = field(default_factory=list)
    hd95_values: list[float] = field(default_factory=list)
    boundary_f1_values: list[float] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


def load_benchmarks_from_csv(
    csv_paths: dict[str, Path],
    metric_column: str = "dice",
) -> dict[str, list[float]]:
    """Load benchmark results from per-method CSV files.

    Parameters
    ----------
    csv_paths : dict
        Mapping of method_name -> CSV path.
    metric_column : str
        Column name to extract (default: "dice").

    Returns
    -------
    dict mapping method_name -> list of metric values.
    """
    results: dict[str, list[float]] = {}
    for method_name, csv_path in csv_paths.items():
        if not csv_path.exists():
            continue
        values: list[float] = []
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                val = row.get(metric_column, "")
                if val and val.lower() != "nan":
                    try:
                        values.append(float(val))
                    except ValueError:
                        pass
        if values:
            results[method_name] = values
    return results


def aggregate_method_comparison(
    method_metrics: dict[str, list[float]],
    reference_method: Optional[str] = None,
    test: str = "wilcoxon",
    alpha: float = 0.05,
) -> dict:
    """Generate a complete comparison summary across methods.

    Parameters
    ----------
    method_metrics : dict
        Mapping of method_name -> list of metric values.
    reference_method : str, optional
        Method to use as reference for pairwise tests. If None, compares all pairs.
    test : str
        "wilcoxon" or "ttest".
    alpha : float
        Significance level.

    Returns
    -------
    dict with keys: summary, pairwise_tests, best_method
    """
    # Summarize each method
    summary = {
        name: summarize_metrics(vals)
        for name, vals in method_metrics.items()
    }

    # Determine best method by mean
    best_method = max(summary.items(), key=lambda x: x[1].get("mean", float("-inf")))[0]

    # Pairwise tests
    if reference_method and reference_method in method_metrics:
        pairwise_tests: dict[str, TestResult] = {}
        for name, vals in method_metrics.items():
            if name == reference_method:
                continue
            ref_vals = method_metrics[reference_method]
            min_len = min(len(vals), len(ref_vals))
            if test == "wilcoxon":
                pairwise_tests[name] = wilcoxon_test(vals[:min_len], ref_vals[:min_len], alpha=alpha)
            else:
                pairwise_tests[name] = paired_ttest(vals[:min_len], ref_vals[:min_len], alpha=alpha)
    else:
        pairwise_tests = compare_all_pairs(method_metrics, test=test, alpha=alpha)

    return {
        "summary": summary,
        "pairwise_tests": {str(k): v for k, v in pairwise_tests.items()},
        "best_method": best_method,
    }


def generate_latex_table(
    method_metrics: dict[str, list[float]],
    reference_method: str,
    metric_name: str = "Dice",
    caption: str = "",
    label: str = "",
) -> str:
    """Generate a LaTeX-formatted comparison table.

    Returns
    -------
    str
        LaTeX table source.
    """
    summary = {name: summarize_metrics(vals) for name, vals in method_metrics.items()}

    # Sort methods by mean descending
    sorted_methods = sorted(
        summary.items(), key=lambda x: x[1].get("mean", float("-inf")), reverse=True
    )

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"  \centering")
    lines.append(r"  \caption{" + caption + r"}")
    lines.append(r"  \label{" + label + r"}")
    lines.append(r"  \begin{tabular}{lcccc}")
    lines.append(r"    \toprule")
    lines.append(
        r"    Method & Mean $\pm$ SD & Median (Q1--Q3) & "
        r"95\% CI & p-value \\"
    )
    lines.append(r"    \midrule")

    # Reference method baseline stats
    ref_summary = summary.get(reference_method, {})
    for method_name, stats in sorted_methods:
        name_display = method_name.replace("_", r"\_")
        mean_val = stats.get("mean", float("nan"))
        std_val = stats.get("std", float("nan"))
        median_val = stats.get("median", float("nan"))
        q1 = stats.get("q1", float("nan"))
        q3 = stats.get("q3", float("nan"))
        ci_low = stats.get("ci95_low", float("nan"))
        ci_high = stats.get("ci95_high", float("nan"))

        if method_name == reference_method:
            p_str = r"\multicolumn{1}{c}{---}"
        else:
            vals = method_metrics.get(method_name, [])
            ref_vals = method_metrics.get(reference_method, [])
            min_len = min(len(vals), len(ref_vals))
            result = wilcoxon_test(vals[:min_len], ref_vals[:min_len])
            if np.isnan(result.p_value):
                p_str = "N/A"
            elif result.p_value < 0.001:
                p_str = r"$<0.001$"
            else:
                p_str = f"{result.p_value:.4f}"
            if result.significant:
                p_str += r"$^*$"

        lines.append(
            f"    {name_display} & "
            f"{mean_val:.4f} $\\pm$ {std_val:.4f} & "
            f"{median_val:.4f} ({q1:.4f}--{q3:.4f}) & "
            f"[{ci_low:.4f}, {ci_high:.4f}] & "
            f"{p_str} \\\\"
        )

    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"  \vspace{4pt}")
    lines.append(
        r"  \small{Mean $\pm$ standard deviation. "
        r"p-values from Wilcoxon signed-rank test vs. "
        + reference_method.replace("_", r"\_")
        + r". $^*p < 0.05$.}"
    )
    lines.append(r"\end{table}")

    return "\n".join(lines)


def plot_benchmark_comparison(
    method_metrics: dict[str, list[float]],
    output_path: Path,
    metric_name: str = "Dice",
    title: str = "",
    figsize: tuple[int, int] = (10, 6),
) -> None:
    """Generate a boxplot or violin plot comparing methods.

    Parameters
    ----------
    method_metrics : dict
        Mapping of method_name -> list of metric values.
    output_path : Path
        Path to save the figure (PNG/PDF).
    metric_name : str
        Name of the metric for axis labels.
    title : str
        Plot title.
    figsize : tuple
        Figure size in inches.
    """
    import matplotlib.pyplot as plt

    method_names = sorted(method_metrics.keys(), key=lambda n: np.mean(method_metrics[n]), reverse=True)
    data = [method_metrics[n] for n in method_names]

    fig, ax = plt.subplots(figsize=figsize)

    # Boxplot with individual points
    bp = ax.boxplot(data, labels=method_names, patch_artist=True, showmeans=True,
                     meanprops=dict(marker="D", markerfacecolor="red", markersize=6))

    # Color boxes
    colors = plt.cm.Set2(np.linspace(0, 1, len(method_names)))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)

    # Overlay individual data points with jitter
    for i, vals in enumerate(data):
        jitter = np.random.normal(0, 0.04, size=len(vals))
        ax.scatter(np.ones(len(vals)) * (i + 1) + jitter, vals, alpha=0.4, s=20, color="black")

    ax.set_ylabel(metric_name)
    ax.set_xlabel("Method")
    if title:
        ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)

    # Rotate x labels for readability
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_comparison_json(
    comparison: dict,
    output_path: Path,
) -> None:
    """Write comparison results to JSON (with TestResult serialization)."""

    def _serialize(obj):
        if isinstance(obj, TestResult):
            return {
                "test_name": obj.test_name,
                "statistic": obj.statistic,
                "p_value": obj.p_value,
                "significant": obj.significant,
                "alpha": obj.alpha,
                "effect_size": obj.effect_size,
                "effect_size_name": obj.effect_size_name,
                "n_samples": obj.n_samples,
                "description": obj.description,
            }
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        return str(obj)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False, default=_serialize)
