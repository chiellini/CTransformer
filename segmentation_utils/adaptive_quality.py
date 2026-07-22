"""Unsupervised quality scoring for adaptive membrane predictions."""

import glob
import math
import os
from collections import defaultdict

import numpy as np
from scipy import ndimage

if "bool" not in np.__dict__:
    np.bool = np.bool_

from skimage.morphology import h_maxima

from utils.data_io import nib_load


SOURCES = ("dmfnet", "tunetr")


def _get_arg(args, name, default=None):
    if args is None:
        return default
    if hasattr(args, "get"):
        return args.get(name, default)
    return getattr(args, name, default)


def _get_float_arg(args, name, default):
    value = _get_arg(args, name, None)
    if value is None:
        return default
    if isinstance(value, str):
        value = value.strip()
        if value.lower() in ("", "none", "null", "default"):
            return default
    return float(value)


def _clip01(value):
    if value is None or not np.isfinite(value):
        return 0.0
    return float(max(0.0, min(1.0, value)))


def _robust_normalize(volume, p_low=1.0, p_high=99.0):
    volume = np.asarray(volume, dtype=np.float32)
    finite = volume[np.isfinite(volume)]
    if finite.size == 0:
        return np.zeros_like(volume, dtype=np.float32)
    low, high = np.percentile(finite, [p_low, p_high])
    if high <= low:
        return np.zeros_like(volume, dtype=np.float32)
    normalized = (volume - low) / (high - low)
    return np.clip(normalized, 0.0, 1.0).astype(np.float32)


def _membrane_threshold_for_array(seg_memb, args):
    threshold = _get_float_arg(args, "membrane_threshold", 204.8)
    finite = seg_memb[np.isfinite(seg_memb)]
    if finite.size and finite.max() <= 1.5 and threshold > 1.5:
        threshold = threshold / 256.0
    elif 0 < threshold <= 1 and finite.size and finite.max() > 1.5:
        threshold = threshold * 256.0
    return threshold


def _triangular_score(value, min_value, target_value, max_value):
    if value <= min_value or value >= max_value:
        return 0.0
    if value == target_value:
        return 1.0
    if value < target_value:
        denom = max(target_value - min_value, 1e-8)
        return _clip01((value - min_value) / denom)
    denom = max(max_value - target_value, 1e-8)
    return _clip01((max_value - value) / denom)


def load_raw_memb_for_candidate(run_data_path, embryo_name, timepoint):
    """Load the raw membrane image for an embryo/timepoint if available."""
    if not run_data_path:
        return None, "", ["raw membrane path unavailable: run_data_path is not set"]

    tp = str(int(timepoint)).zfill(3)
    exact_path = os.path.join(
        os.fspath(run_data_path),
        embryo_name,
        "RawMemb",
        "{}_{}_rawMemb.nii.gz".format(embryo_name, tp),
    )
    if os.path.exists(exact_path):
        return nib_load(exact_path), exact_path, []

    candidates = sorted(glob.glob(os.path.join(
        os.fspath(run_data_path),
        embryo_name,
        "RawMemb",
        "{}_{}*rawMemb.nii.gz".format(embryo_name, tp),
    )))
    if candidates:
        return nib_load(candidates[0]), candidates[0], []

    return None, exact_path, ["raw membrane file not found: {}".format(exact_path)]


def compute_candidate_metrics(seg_memb, raw_memb=None, args=None):
    """Compute unsupervised quality metrics for one SegMemb candidate."""
    warnings = []
    seg_memb = np.asarray(seg_memb, dtype=np.float32)
    finite = seg_memb[np.isfinite(seg_memb)]
    if finite.size == 0:
        return {
            "coverage": 0.0,
            "coverage_score": 0.0,
            "dynamic_range": 0.0,
            "dynamic_range_score": 0.0,
            "raw_alignment": 0.0,
            "raw_alignment_score": 0.0,
            "cell_candidate_count": 0,
        }, ["SegMemb has no finite values"]

    threshold = _membrane_threshold_for_array(seg_memb, args)
    membrane_mask = seg_memb > threshold
    coverage = float(membrane_mask.mean())
    coverage_score = _triangular_score(
        coverage,
        _get_float_arg(args, "adaptive_min_membrane_coverage", 0.01),
        _get_float_arg(args, "adaptive_target_membrane_coverage", 0.18),
        _get_float_arg(args, "adaptive_max_membrane_coverage", 0.60),
    )

    p05, p50, p90, p95 = np.percentile(finite, [5, 50, 90, 95])
    dynamic_range = float(p95 - p05)
    dynamic_good = _get_float_arg(args, "adaptive_dynamic_range_good", 80.0)
    dynamic_range_score = _clip01(dynamic_range / max(dynamic_good, 1e-8))

    raw_alignment = 0.0
    raw_alignment_score = 0.5
    if raw_memb is None:
        warnings.append("raw membrane unavailable; raw-alignment metric set to neutral")
    else:
        raw_memb = np.asarray(raw_memb, dtype=np.float32)
        if tuple(raw_memb.shape) != tuple(seg_memb.shape):
            warnings.append(
                "raw membrane shape {} != SegMemb shape {}; raw-alignment metric set to neutral".format(
                    raw_memb.shape, seg_memb.shape
                )
            )
        else:
            raw_norm = _robust_normalize(
                raw_memb,
                p_low=_get_float_arg(args, "adaptive_raw_percentile_low", 1.0),
                p_high=_get_float_arg(args, "adaptive_raw_percentile_high", 99.0),
            )
            high_mask = seg_memb >= p90
            low_mask = seg_memb <= p50
            if high_mask.sum() == 0 or low_mask.sum() == 0:
                warnings.append("raw-alignment masks are empty; metric set to neutral")
            else:
                raw_alignment = float(raw_norm[high_mask].mean() - raw_norm[low_mask].mean())
                raw_alignment_score = _clip01(
                    (raw_alignment + _get_float_arg(args, "adaptive_raw_alignment_offset", 0.05)) /
                    _get_float_arg(args, "adaptive_raw_alignment_scale", 0.30)
                )

    cell_mask = np.logical_not(membrane_mask)
    if cell_mask.any() and np.logical_not(cell_mask).any():
        opened_cell_mask = ndimage.binary_opening(cell_mask)
        if opened_cell_mask.sum() == 0:
            opened_cell_mask = cell_mask
        cell_distance = ndimage.distance_transform_edt(opened_cell_mask)
        local_max_h = _get_float_arg(args, "adaptive_local_max_h", 1.0)
        maxima_mask = h_maxima(cell_distance, local_max_h)
        _, cell_candidate_count = ndimage.label(maxima_mask)
    else:
        cell_candidate_count = 0
        warnings.append("membrane threshold produced empty membrane or cell mask")

    return {
        "threshold": float(threshold),
        "coverage": coverage,
        "coverage_score": float(coverage_score),
        "dynamic_range": dynamic_range,
        "dynamic_range_score": float(dynamic_range_score),
        "raw_alignment": raw_alignment,
        "raw_alignment_score": float(raw_alignment_score),
        "cell_candidate_count": int(cell_candidate_count),
    }, warnings


def _count_smooth_scores(rows, args):
    rows_by_source = defaultdict(list)
    for row in rows:
        rows_by_source[row["source"]].append(row)

    sigma = _get_float_arg(args, "adaptive_count_change_sigma", 0.50)
    min_count = _get_float_arg(args, "adaptive_min_cell_candidates", 1)
    max_count = _get_float_arg(args, "adaptive_max_cell_candidates", 5000)

    for source_rows in rows_by_source.values():
        source_rows.sort(key=lambda row: int(row["timepoint"]))
        counts = [float(row["metrics"].get("cell_candidate_count", 0)) for row in source_rows]
        for idx, row in enumerate(source_rows):
            count = counts[idx]
            if count < min_count or count > max_count:
                smooth_score = 0.0
            else:
                neighbor_counts = []
                if idx > 0 and counts[idx - 1] > 0:
                    neighbor_counts.append(counts[idx - 1])
                if idx + 1 < len(counts) and counts[idx + 1] > 0:
                    neighbor_counts.append(counts[idx + 1])
                if not neighbor_counts:
                    smooth_score = 0.7
                else:
                    neighbor_count = float(np.median(neighbor_counts))
                    log_change = abs(math.log((count + 1.0) / (neighbor_count + 1.0)))
                    smooth_score = math.exp(-log_change / max(sigma, 1e-8))
            row["metrics"]["cell_count_smooth_score"] = float(_clip01(smooth_score))


def _stage_for_timepoint(timepoint, args):
    early_max = _get_arg(args, "adaptive_early_max_tp", None)
    if early_max is None:
        early_max = _get_arg(args, "blend_start", 100)
        try:
            early_max = int(early_max) - 1
        except (TypeError, ValueError):
            early_max = 99
    middle_max = _get_arg(args, "adaptive_middle_max_tp", None)
    if middle_max is None:
        middle_max = _get_arg(args, "blend_end", 150)
    try:
        early_max = int(early_max)
    except (TypeError, ValueError):
        early_max = 99
    try:
        middle_max = int(middle_max)
    except (TypeError, ValueError):
        middle_max = 150

    timepoint = int(timepoint)
    if timepoint <= early_max:
        return "early"
    if timepoint <= middle_max:
        return "middle"
    return "late"


def _source_prior(row, args):
    source = row.get("source")
    stage = _stage_for_timepoint(row.get("timepoint", 0), args)
    source_priors = _get_arg(args, "adaptive_source_priors", {})
    prior = None
    if isinstance(source_priors, dict):
        source_prior_cfg = source_priors.get(source, {})
        if isinstance(source_prior_cfg, dict):
            prior = source_prior_cfg.get(stage, source_prior_cfg.get("default", None))
        elif source_prior_cfg not in (None, ""):
            prior = source_prior_cfg
    if prior is None:
        prior = _get_arg(args, "adaptive_prior_{}_{}".format(source, stage), None)
    if prior is None:
        prior = _get_arg(args, "adaptive_prior_{}".format(source), 1.0)
    try:
        return float(prior)
    except (TypeError, ValueError):
        return 1.0


def score_candidates_for_embryo(candidate_rows, args=None):
    """Add scalar quality scores to candidate rows for one embryo."""
    _count_smooth_scores(candidate_rows, args)
    weights = {
        "raw_alignment_score": _get_float_arg(args, "adaptive_weight_raw_alignment", 0.45),
        "coverage_score": _get_float_arg(args, "adaptive_weight_coverage", 0.20),
        "dynamic_range_score": _get_float_arg(args, "adaptive_weight_dynamic_range", 0.15),
        "cell_count_smooth_score": _get_float_arg(args, "adaptive_weight_cell_count", 0.20),
    }
    prior_weight = _get_float_arg(args, "adaptive_weight_source_prior", 0.0)
    total_weight = sum(max(0.0, weight) for weight in weights.values()) + max(0.0, prior_weight)
    if total_weight <= 0:
        total_weight = 1.0

    prior_by_row = {}
    max_prior_by_timepoint = defaultdict(float)
    for row in candidate_rows:
        source_prior = max(0.0, _source_prior(row, args))
        prior_by_row[id(row)] = source_prior
        timepoint = int(row.get("timepoint", 0))
        max_prior_by_timepoint[timepoint] = max(max_prior_by_timepoint[timepoint], source_prior)

    for row in candidate_rows:
        metrics = row["metrics"]
        score = 0.0
        for metric_name, weight in weights.items():
            score += max(0.0, weight) * _clip01(float(metrics.get(metric_name, 0.0)))
        source_prior = prior_by_row[id(row)]
        max_source_prior = max_prior_by_timepoint[int(row.get("timepoint", 0))]
        source_prior_score = source_prior / max(max_source_prior, 1e-8) if max_source_prior > 0 else 0.0
        metrics["source_prior"] = source_prior
        metrics["source_prior_score"] = _clip01(source_prior_score)
        score += max(0.0, prior_weight) * _clip01(source_prior_score)
        row["quality_score"] = float(score / total_weight)
    return candidate_rows


def _sources_from_rows(rows, sources=None):
    if sources is not None:
        return tuple(sources)
    discovered_sources = []
    seen_sources = set()
    for row in rows:
        source = row.get("source")
        if source and source not in seen_sources:
            seen_sources.add(source)
            discovered_sources.append(source)
    return tuple(discovered_sources or SOURCES)


def _get_int_arg(args, name, default):
    value = _get_arg(args, name, None)
    if value is None:
        return default
    if isinstance(value, str):
        value = value.strip()
        if value.lower() in ("", "none", "null", "default"):
            return default
    return int(value)


def smooth_model_path_with_switch_penalty(candidate_scores, switch_penalty=0.25, sources=None):
    """Choose one source over time with a penalty for switching sources."""
    if not candidate_scores:
        return {}

    sources = tuple(sources or SOURCES)
    sorted_scores = sorted(candidate_scores, key=lambda row: int(row["timepoint"]))
    dp = []
    back = []
    switch_penalty = float(switch_penalty)

    for idx, score_row in enumerate(sorted_scores):
        dp_row = {}
        back_row = {}
        for source in sources:
            source_score = score_row.get(source)
            if source_score is None:
                dp_row[source] = -1e12
                back_row[source] = None
                continue
            if idx == 0:
                dp_row[source] = float(source_score)
                back_row[source] = None
                continue
            best_prev_source = None
            best_prev_score = -1e12
            for prev_source in sources:
                transition_score = dp[idx - 1][prev_source]
                if prev_source != source:
                    transition_score -= switch_penalty
                if transition_score > best_prev_score:
                    best_prev_score = transition_score
                    best_prev_source = prev_source
            dp_row[source] = float(source_score) + best_prev_score
            back_row[source] = best_prev_source
        dp.append(dp_row)
        back.append(back_row)

    last_source = max(sources, key=lambda source: dp[-1][source])
    choices = {}
    for idx in range(len(sorted_scores) - 1, -1, -1):
        timepoint = int(sorted_scores[idx]["timepoint"])
        choices[timepoint] = last_source
        last_source = back[idx][last_source]
        if last_source is None and idx > 0:
            last_source = max(sources, key=lambda source: dp[idx - 1][source])
    return choices


def _softmax_weights(source_scores, temperature, top_k=None):
    available = [(source, float(score)) for source, score in source_scores.items() if score is not None]
    available.sort(key=lambda item: item[1], reverse=True)
    if top_k is not None and int(top_k) > 0:
        available = available[:int(top_k)]
    if not available:
        return {}

    scaled = [(source, score / max(float(temperature), 1e-8)) for source, score in available]
    max_score = max(score for _, score in scaled)
    exp_scores = [(source, math.exp(score - max_score)) for source, score in scaled]
    denom = sum(score for _, score in exp_scores)
    if denom <= 0:
        weight = 1.0 / float(len(exp_scores))
        return {source: weight for source, _ in exp_scores}
    return {source: score / denom for source, score in exp_scores}


def choose_sources_for_embryo(scored_rows, args=None, sources=None):
    """Return per-timepoint adaptive choices after optional temporal smoothing.

    This remains backward-compatible with the original two-source DMFNet/TUNETr
    workflow, but also supports an arbitrary source list. Each returned decision
    contains a generic ``weights`` dictionary for multi-source selection/fusion.
    """
    sources = _sources_from_rows(scored_rows, sources=sources)
    by_timepoint = defaultdict(dict)
    for row in scored_rows:
        by_timepoint[int(row["timepoint"])][row["source"]] = row

    score_rows = []
    for timepoint in sorted(by_timepoint):
        score_row = {"timepoint": timepoint}
        for source in sources:
            score_row[source] = by_timepoint[timepoint].get(source, {}).get("quality_score")
        score_rows.append(score_row)

    selection_mode = str(_get_arg(args, "selection_mode", "winner")).lower()
    if selection_mode in ("per_frame", "frame", "greedy"):
        smoothed_choices = {}
        for score_row in score_rows:
            available = {source: score_row[source] for source in sources if score_row.get(source) is not None}
            if available:
                smoothed_choices[int(score_row["timepoint"])] = max(available, key=available.get)
    else:
        smoothed_choices = smooth_model_path_with_switch_penalty(
            score_rows,
            switch_penalty=_get_float_arg(args, "switch_penalty", 0.25),
            sources=sources,
        )

    adaptive_mode = str(_get_arg(args, "adaptive_mode", "")).lower()
    ambiguous_margin = _get_float_arg(args, "ambiguous_margin", 0.05)
    ambiguous_action = str(_get_arg(args, "ambiguous_action", "winner")).lower()
    if adaptive_mode in ("select_or_fuse", "select_or_blend", "fuse", "blend") and ambiguous_action == "winner":
        ambiguous_action = "blend"
    softmax_temperature = _get_float_arg(args, "adaptive_softmax_temperature", 0.10)
    top_k = _get_int_arg(args, "adaptive_top_k", len(sources))

    decisions = {}
    for score_row in score_rows:
        timepoint = int(score_row["timepoint"])
        source_scores = {source: score_row.get(source) for source in sources}
        available = {source: score for source, score in source_scores.items() if score is not None}
        if not available:
            continue

        chosen_source = smoothed_choices.get(timepoint)
        if chosen_source is None or chosen_source not in available:
            chosen_source = max(available, key=available.get)

        sorted_scores = sorted(available.items(), key=lambda item: item[1], reverse=True)
        best_score = float(sorted_scores[0][1])
        second_score = float(sorted_scores[1][1]) if len(sorted_scores) > 1 else None
        margin = None if second_score is None else best_score - second_score

        weights = {source: 0.0 for source in sources}
        weights[chosen_source] = 1.0
        final_source = chosen_source
        if ambiguous_action in ("blend", "fuse", "mix") and margin is not None and margin <= ambiguous_margin:
            weights = {source: 0.0 for source in sources}
            weights.update(_softmax_weights(
                available,
                temperature=softmax_temperature,
                top_k=top_k,
            ))
            final_source = "blend"

        decision = {
            "source": final_source,
            "winner_source": chosen_source,
            "weights": weights,
            "score_margin": margin,
        }
        for source in sources:
            decision["{}_score".format(source)] = source_scores.get(source)

        # Backward-compatible fields consumed by the original two-source mixer.
        if "dmfnet" in sources:
            decision["dmfnet_score"] = source_scores.get("dmfnet")
        if "tunetr" in sources:
            decision["tunetr_score"] = source_scores.get("tunetr")
            decision["tunetr_weight"] = float(weights.get("tunetr", 0.0))
        decisions[timepoint] = decision
    return decisions
