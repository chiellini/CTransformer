"""Statistical testing utilities for benchmark comparisons.

Provides standard hypothesis tests and effect sizes required by the
Nature Methods revision (p < 0.05, two-sided tests).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Optional, Sequence

import numpy as np


@dataclass
class TestResult:
    test_name: str
    statistic: float
    p_value: float
    significant: bool
    alpha: float = 0.05
    effect_size: Optional[float] = None
    effect_size_name: str = ""
    n_samples: int = 0
    description: str = ""


def paired_ttest(
    x: Sequence[float],
    y: Sequence[float],
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> TestResult:
    """Paired Student's t-test.

    Parameters
    ----------
    x, y : sequence of float
        Paired measurements.
    alpha : float
        Significance level (default 0.05).
    alternative : str
        "two-sided", "greater", or "less".

    Returns
    -------
    TestResult
    """
    from scipy import stats as scipy_stats

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    # Remove pairs where either is NaN
    valid = ~(np.isnan(x_arr) | np.isnan(y_arr))
    x_arr = x_arr[valid]
    y_arr = y_arr[valid]

    if len(x_arr) < 3:
        return TestResult(
            test_name="paired t-test",
            statistic=float("nan"),
            p_value=float("nan"),
            significant=False,
            alpha=alpha,
            n_samples=len(x_arr),
            description="Insufficient samples (< 3)",
        )

    result = scipy_stats.ttest_rel(x_arr, y_arr, alternative=alternative)
    d = cohens_d(x_arr, y_arr, paired=True)

    return TestResult(
        test_name="paired t-test",
        statistic=float(result.statistic),
        p_value=float(result.pvalue),
        significant=float(result.pvalue) < alpha,
        alpha=alpha,
        effect_size=d,
        effect_size_name="Cohen's d",
        n_samples=len(x_arr),
    )


def wilcoxon_test(
    x: Sequence[float],
    y: Sequence[float],
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> TestResult:
    """Wilcoxon signed-rank test (non-parametric paired test).

    Parameters
    ----------
    x, y : sequence of float
        Paired measurements.
    alpha : float
        Significance level.
    alternative : str
        "two-sided", "greater", or "less".

    Returns
    -------
    TestResult
    """
    from scipy import stats as scipy_stats

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    valid = ~(np.isnan(x_arr) | np.isnan(y_arr))
    x_arr = x_arr[valid]
    y_arr = y_arr[valid]

    if len(x_arr) < 5:
        return TestResult(
            test_name="Wilcoxon signed-rank",
            statistic=float("nan"),
            p_value=float("nan"),
            significant=False,
            alpha=alpha,
            n_samples=len(x_arr),
            description="Insufficient samples (< 5)",
        )

    diff = x_arr - y_arr
    # Remove zero differences
    nonzero = diff != 0
    if nonzero.sum() < 3:
        return TestResult(
            test_name="Wilcoxon signed-rank",
            statistic=float("nan"),
            p_value=float("nan"),
            significant=False,
            alpha=alpha,
            n_samples=int(nonzero.sum()),
            description="Too few non-zero differences",
        )

    result = scipy_stats.wilcoxon(x_arr, y_arr, alternative=alternative)

    # Rank-biserial correlation as effect size
    rbc = float((nonzero.sum() - np.sum(diff[nonzero] < 0) * 2) / nonzero.sum()) if nonzero.sum() > 0 else 0.0

    return TestResult(
        test_name="Wilcoxon signed-rank",
        statistic=float(result.statistic),
        p_value=float(result.pvalue),
        significant=float(result.pvalue) < alpha,
        alpha=alpha,
        effect_size=abs(rbc),
        effect_size_name="rank-biserial r",
        n_samples=len(x_arr),
    )


def cohens_d(
    x: Sequence[float],
    y: Sequence[float],
    paired: bool = True,
) -> float:
    """Cohen's d effect size.

    For paired data, uses the mean difference divided by the SD of differences.
    For independent data, uses pooled SD.

    Returns
    -------
    float
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    valid = ~(np.isnan(x_arr) | np.isnan(y_arr))
    x_arr = x_arr[valid]
    y_arr = y_arr[valid]

    if len(x_arr) < 3:
        return float("nan")

    if paired:
        diff = x_arr - y_arr
        sd = np.std(diff, ddof=1)
        return float(np.mean(diff) / sd) if sd > 0 else 0.0
    else:
        # Pooled SD
        n1, n2 = len(x_arr), len(y_arr)
        s1 = np.var(x_arr, ddof=1)
        s2 = np.var(y_arr, ddof=1)
        pooled_sd = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
        return float((np.mean(x_arr) - np.mean(y_arr)) / pooled_sd) if pooled_sd > 0 else 0.0


def bootstrap_ci(
    data: Sequence[float],
    statistic_fn: callable = np.mean,
    n_bootstrap: int = 10000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap confidence interval for a statistic.

    Returns
    -------
    tuple of (estimate, lower_bound, upper_bound)
    """
    rng = np.random.RandomState(seed)
    arr = np.asarray(data, dtype=np.float64)
    arr = arr[~np.isnan(arr)]

    if len(arr) < 3:
        return float("nan"), float("nan"), float("nan")

    estimate = statistic_fn(arr)
    bootstrap_estimates = np.zeros(n_bootstrap)
    for i in range(n_bootstrap):
        sample = rng.choice(arr, size=len(arr), replace=True)
        bootstrap_estimates[i] = statistic_fn(sample)

    alpha = (1.0 - ci_level) / 2.0
    lower = float(np.percentile(bootstrap_estimates, 100 * alpha))
    upper = float(np.percentile(bootstrap_estimates, 100 * (1 - alpha)))
    return estimate, lower, upper


def multiple_comparison_correction(
    p_values: list[float],
    method: str = "bonferroni",
) -> list[float]:
    """Adjust p-values for multiple comparisons.

    Parameters
    ----------
    p_values : list of float
        Raw p-values.
    method : str
        "bonferroni" or "fdr" (Benjamini-Hochberg).

    Returns
    -------
    list of float
        Adjusted p-values.
    """
    if method == "bonferroni":
        n = len(p_values)
        return [min(p * n, 1.0) for p in p_values]
    elif method in ("fdr", "bh"):
        # Benjamini-Hochberg
        n = len(p_values)
        indexed = sorted(enumerate(p_values), key=lambda x: x[1])
        adjusted = [0.0] * n
        for rank, (idx, p) in enumerate(indexed):
            adjusted[idx] = min(p * n / (rank + 1), 1.0)
        # Ensure monotonicity
        for i in range(n - 2, -1, -1):
            adjusted[i] = min(adjusted[i], adjusted[i + 1])
        return adjusted
    else:
        raise ValueError(f"Unknown correction method: {method}")


def compare_all_pairs(
    method_metrics: dict[str, list[float]],
    test: str = "wilcoxon",
    alpha: float = 0.05,
    correction: str = "bonferroni",
) -> dict[tuple[str, str], TestResult]:
    """Pairwise comparison of all methods.

    Parameters
    ----------
    method_metrics : dict
        Mapping of method name -> list of metric values.
    test : str
        "wilcoxon" or "ttest".
    alpha : float
        Significance level.
    correction : str
        Multiple comparison correction method.

    Returns
    -------
    dict mapping (method_a, method_b) -> TestResult
    """
    results: dict[tuple[str, str], TestResult] = {}
    method_names = sorted(method_metrics.keys())
    pairs = list(combinations(method_names, 2))

    for a, b in pairs:
        x = method_metrics[a]
        y = method_metrics[b]
        # Align lengths
        min_len = min(len(x), len(y))
        if test == "wilcoxon":
            result = wilcoxon_test(x[:min_len], y[:min_len], alpha=alpha)
        else:
            result = paired_ttest(x[:min_len], y[:min_len], alpha=alpha)
        results[(a, b)] = result

    # Apply correction
    if correction:
        raw_p = [results[p].p_value for p in pairs]
        adjusted_p = multiple_comparison_correction(raw_p, method=correction)
        for pair, adj_p in zip(pairs, adjusted_p):
            results[pair].p_value = adj_p
            results[pair].significant = adj_p < alpha

    return results


def summarize_metrics(
    values: Sequence[float],
) -> dict:
    """Compute summary statistics for a set of metric values.

    Returns
    -------
    dict with keys: n, mean, std, median, q1, q3, min, max, ci95_low, ci95_high
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]

    if len(arr) == 0:
        return {"n": 0, "mean": float("nan")}

    mean_val = float(np.mean(arr))
    _, ci_low, ci_high = bootstrap_ci(arr, statistic_fn=np.mean)

    return {
        "n": len(arr),
        "mean": mean_val,
        "std": float(np.std(arr, ddof=1)),
        "median": float(np.median(arr)),
        "q1": float(np.percentile(arr, 25)),
        "q3": float(np.percentile(arr, 75)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "ci95_low": ci_low,
        "ci95_high": ci_high,
    }
