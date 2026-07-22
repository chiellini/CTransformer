"""Utilities for mixing adaptive membrane predictions."""

import csv
import glob
import multiprocessing as mp
import os
from collections import defaultdict

import numpy as np

from segmentation_utils.adaptive_quality import (
    choose_sources_for_embryo,
    compute_candidate_metrics,
    load_raw_memb_for_candidate,
    score_candidates_for_embryo,
)
from utils.data_io import nib_load, nib_save


SEG_MEMB_SUFFIX = "_segMemb"
METRIC_COLUMNS = [
    "threshold",
    "coverage",
    "coverage_score",
    "dynamic_range",
    "dynamic_range_score",
    "raw_alignment",
    "raw_alignment_score",
    "cell_candidate_count",
    "cell_count_smooth_score",
    "source_prior",
    "source_prior_score",
]
LEGACY_SOURCES = ("dmfnet", "tunetr")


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


def _get_int_arg(args, name, default):
    value = _get_arg(args, name, None)
    if value is None:
        return default
    if isinstance(value, str):
        value = value.strip()
        if value.lower() in ("", "none", "null", "default"):
            return default
    return int(value)


def _get_bool_arg(args, name, default=False):
    value = _get_arg(args, name, None)
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "y", "on")
    return bool(value)


def _as_plain_value(value):
    if isinstance(value, dict):
        return {key: _as_plain_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_as_plain_value(item) for item in value]
    return value


def _strip_nii_suffix(file_name):
    if file_name.endswith(".nii.gz"):
        return file_name[:-7]
    if file_name.endswith(".nii"):
        return file_name[:-4]
    return os.path.splitext(file_name)[0]


def parse_seg_memb_name(file_path):
    """Return (embryo_name, timepoint) from <embryo>_<tp>_segMemb.nii.gz."""
    stem = _strip_nii_suffix(os.path.basename(file_path))
    if not stem.endswith(SEG_MEMB_SUFFIX):
        raise ValueError("Not a SegMemb file name: {}".format(file_path))
    core_name = stem[:-len(SEG_MEMB_SUFFIX)]
    parts = core_name.split("_")
    if len(parts) < 2 or not parts[1].isdigit():
        raise ValueError("Cannot parse embryo/timepoint from {}".format(file_path))
    return parts[0], int(parts[1])


def _as_list(value):
    if value is None:
        return None
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return list(value)


def _collect_seg_memb_files(root, embryo_names=None):
    embryo_names = _as_list(embryo_names)
    patterns = []
    if embryo_names:
        for embryo_name in embryo_names:
            patterns.append(os.path.join(root, embryo_name, "SegMemb", "*{}.nii.gz".format(SEG_MEMB_SUFFIX)))
    else:
        patterns.append(os.path.join(root, "*", "SegMemb", "*{}.nii.gz".format(SEG_MEMB_SUFFIX)))
        patterns.append(os.path.join(root, "**", "*{}.nii.gz".format(SEG_MEMB_SUFFIX)))

    file_paths = []
    seen_paths = set()
    for pattern in patterns:
        for file_path in glob.glob(pattern, recursive=True):
            if file_path not in seen_paths:
                seen_paths.add(file_path)
                file_paths.append(file_path)
    file_paths.sort()
    return file_paths


def _build_prediction_map(root, embryo_names=None, timepoint_min=None, timepoint_max=None):
    prediction_map = {}
    for file_path in _collect_seg_memb_files(root, embryo_names=embryo_names):
        embryo_name, timepoint = parse_seg_memb_name(file_path)
        if timepoint_min is not None and timepoint < int(timepoint_min):
            continue
        if timepoint_max is not None and timepoint > int(timepoint_max):
            continue
        key = (embryo_name, timepoint)
        if key in prediction_map:
            raise ValueError(
                "Duplicate SegMemb predictions for {}_{:03d}: {} and {}".format(
                    embryo_name, timepoint, prediction_map[key], file_path
                )
            )
        prediction_map[key] = file_path
    return prediction_map


def tunetr_weight_for_timepoint(timepoint, blend_start, blend_end):
    """Compute TUNETr weight for a timepoint.

    A hard switch is represented by blend_start == blend_end. In that case,
    timepoints before the boundary use DMFNet and timepoints at/after the
    boundary use TUNETr.
    """
    blend_start = int(blend_start)
    blend_end = int(blend_end)
    if blend_end < blend_start:
        raise ValueError("blend_end ({}) must be >= blend_start ({})".format(blend_end, blend_start))
    if blend_start == blend_end:
        return 0.0 if int(timepoint) < blend_start else 1.0
    if int(timepoint) <= blend_start:
        return 0.0
    if int(timepoint) >= blend_end:
        return 1.0
    return float(int(timepoint) - blend_start) / float(blend_end - blend_start)


def _mix_arrays(dmfnet_path, tunetr_path, tunetr_weight, allow_single_source_blend_fallback=False):
    warnings = []

    has_dmfnet = bool(dmfnet_path)
    has_tunetr = bool(tunetr_path)
    if tunetr_weight <= 0.0:
        if has_dmfnet:
            return nib_load(dmfnet_path).astype(np.float32), "dmfnet", warnings
        if has_tunetr:
            warnings.append("DMFNet source missing; fell back to TUNETr")
            return nib_load(tunetr_path).astype(np.float32), "tunetr_fallback", warnings
    if tunetr_weight >= 1.0:
        if has_tunetr:
            return nib_load(tunetr_path).astype(np.float32), "tunetr", warnings
        if has_dmfnet:
            warnings.append("TUNETr source missing; fell back to DMFNet")
            return nib_load(dmfnet_path).astype(np.float32), "dmfnet_fallback", warnings

    if not has_dmfnet or not has_tunetr:
        if not allow_single_source_blend_fallback:
            missing = "DMFNet" if not has_dmfnet else "TUNETr"
            raise FileNotFoundError("{} source is required for blended adaptive prediction".format(missing))
        if has_dmfnet:
            warnings.append("TUNETr source missing during blend; fell back to DMFNet")
            return nib_load(dmfnet_path).astype(np.float32), "dmfnet_fallback", warnings
        if has_tunetr:
            warnings.append("DMFNet source missing during blend; fell back to TUNETr")
            return nib_load(tunetr_path).astype(np.float32), "tunetr_fallback", warnings

    dmfnet_arr = nib_load(dmfnet_path).astype(np.float32)
    tunetr_arr = nib_load(tunetr_path).astype(np.float32)
    if dmfnet_arr.shape != tunetr_arr.shape:
        raise ValueError(
            "Shape mismatch for adaptive blend: {} has {}, {} has {}".format(
                dmfnet_path, dmfnet_arr.shape, tunetr_path, tunetr_arr.shape
            )
        )
    mixed_arr = (1.0 - float(tunetr_weight)) * dmfnet_arr + float(tunetr_weight) * tunetr_arr
    return mixed_arr, "blend", warnings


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


def _mix_weighted_source_rows(source_rows_by_name, weights, quality_args=None):
    warnings = []
    active_sources = []
    for source, weight in weights.items():
        row = source_rows_by_name.get(source)
        if row is None:
            if float(weight) > 0:
                warnings.append("{} source missing during fusion; its weight was dropped".format(source))
            continue
        if float(weight) > 0:
            active_sources.append((source, row, float(weight)))

    if not active_sources:
        available_sources = sorted(source_rows_by_name)
        if not available_sources:
            raise FileNotFoundError("No source rows available for adaptive fusion")
        source = available_sources[0]
        warnings.append("no positive adaptive weight; fell back to {}".format(source))
        return nib_load(source_rows_by_name[source]["path"]).astype(np.float32), "{}_fallback".format(source), warnings

    if len(active_sources) == 1:
        source, row, _ = active_sources[0]
        return nib_load(row["path"]).astype(np.float32), source, warnings

    total_weight = sum(weight for _, _, weight in active_sources)
    if total_weight <= 0:
        total_weight = 1.0
    normalized_sources = [(source, row, weight / total_weight) for source, row, weight in active_sources]

    arrays = []
    reference_shape = None
    for source, row, weight in normalized_sources:
        array = nib_load(row["path"]).astype(np.float32)
        if reference_shape is None:
            reference_shape = array.shape
        elif tuple(array.shape) != tuple(reference_shape):
            raise ValueError(
                "Shape mismatch for adaptive fusion: {} has {}, expected {}".format(
                    row["path"], array.shape, reference_shape
                )
            )
        arrays.append((source, array, weight))

    normalization = str(_get_arg(quality_args, "adaptive_fusion_normalization", "robust")).lower()
    if normalization in ("none", "raw"):
        mixed_arr = np.zeros(reference_shape, dtype=np.float32)
        for _, array, weight in arrays:
            mixed_arr += float(weight) * array
        return mixed_arr, "blend", warnings

    p_low = _get_float_arg(quality_args, "adaptive_fusion_percentile_low", 1.0)
    p_high = _get_float_arg(quality_args, "adaptive_fusion_percentile_high", 99.0)
    output_scale = _get_float_arg(quality_args, "adaptive_fusion_output_scale", 256.0)
    mixed_arr = np.zeros(reference_shape, dtype=np.float32)
    for _, array, weight in arrays:
        mixed_arr += float(weight) * _robust_normalize(array, p_low=p_low, p_high=p_high)
    return mixed_arr * output_scale, "blend", warnings


def _format_metric(value):
    if value is None:
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    try:
        return "{:.6f}".format(float(value))
    except (TypeError, ValueError):
        return str(value)


def _append_unique(values, item):
    if item not in values:
        values.append(item)


def _save_decision_csv(decision_csv_path, decision_rows, source_names=None):
    csv_dir = os.path.dirname(decision_csv_path)
    if csv_dir and not os.path.isdir(csv_dir):
        os.makedirs(csv_dir)

    source_names = tuple(source_names or LEGACY_SOURCES)
    fieldnames = []
    for field_name in (
            "embryo",
            "timepoint",
            "adaptive_policy",
            "tunetr_weight",
            "source",
            "winner_source",
            "score_margin",
            "source_weights",
            "raw_memb_path",
            "output_path",
            "warning"):
        _append_unique(fieldnames, field_name)

    for source in LEGACY_SOURCES:
        _append_unique(fieldnames, "{}_score".format(source))
        _append_unique(fieldnames, "{}_path".format(source))
    for source in source_names:
        _append_unique(fieldnames, "{}_score".format(source))
        _append_unique(fieldnames, "{}_weight".format(source))
        _append_unique(fieldnames, "{}_path".format(source))
        for metric_name in METRIC_COLUMNS:
            _append_unique(fieldnames, "{}_{}".format(source, metric_name))

    with open(decision_csv_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(decision_rows)


def _update_summary(summary, source_name):
    summary["processed"] += 1
    if source_name.startswith("dmfnet"):
        summary["dmfnet"] += 1
    elif source_name.startswith("tunetr"):
        summary["tunetr"] += 1
    elif source_name == "blend":
        summary["blend"] += 1
    if "fallback" in source_name:
        summary["fallback"] += 1

    source_counts = summary.setdefault("source_counts", {})
    source_counts[source_name] = source_counts.get(source_name, 0) + 1


def _mix_timepoint_policy(
        dmfnet_map,
        tunetr_map,
        output_root,
        blend_start,
        blend_end,
        decision_csv_path,
        allow_single_source_blend_fallback):
    all_keys = sorted(set(dmfnet_map.keys()) | set(tunetr_map.keys()))
    decision_rows = []
    summary = {
        "processed": 0,
        "dmfnet": 0,
        "tunetr": 0,
        "blend": 0,
        "fallback": 0,
        "decision_csv_path": decision_csv_path,
    }

    for embryo_name, timepoint in all_keys:
        tunetr_weight = tunetr_weight_for_timepoint(timepoint, blend_start, blend_end)
        dmfnet_path = dmfnet_map.get((embryo_name, timepoint))
        tunetr_path = tunetr_map.get((embryo_name, timepoint))
        mixed_arr, source_name, warnings = _mix_arrays(
            dmfnet_path,
            tunetr_path,
            tunetr_weight,
            allow_single_source_blend_fallback=allow_single_source_blend_fallback,
        )

        save_path = os.path.join(
            output_root,
            embryo_name,
            "SegMemb",
            "{}_{:03d}_segMemb.nii.gz".format(embryo_name, timepoint),
        )
        nib_save(np.rint(mixed_arr).astype(np.int16), save_path)
        _update_summary(summary, source_name)

        decision_rows.append({
            "embryo": embryo_name,
            "timepoint": "{:03d}".format(timepoint),
            "adaptive_policy": "timepoint",
            "tunetr_weight": "{:.6f}".format(float(tunetr_weight)),
            "source": source_name,
            "winner_source": source_name.replace("_fallback", ""),
            "dmfnet_path": dmfnet_path or "",
            "tunetr_path": tunetr_path or "",
            "output_path": save_path,
            "warning": "; ".join(warnings),
        })

    _save_decision_csv(decision_csv_path, decision_rows, source_names=LEGACY_SOURCES)
    return summary


def _candidate_row(embryo_name, timepoint, source, source_path, raw_memb, raw_memb_path, quality_args):
    seg_memb = nib_load(source_path)
    metrics, warnings = compute_candidate_metrics(seg_memb, raw_memb=raw_memb, args=quality_args)
    return {
        "embryo": embryo_name,
        "timepoint": int(timepoint),
        "source": source,
        "path": source_path,
        "raw_memb_path": raw_memb_path,
        "metrics": metrics,
        "warnings": warnings,
    }


_WORKER_SOURCE_NAMES = ()
_WORKER_RUN_DATA_PATH = None
_WORKER_QUALITY_ARGS = None


def _init_candidate_worker(source_names, run_data_path, quality_args):
    global _WORKER_SOURCE_NAMES, _WORKER_RUN_DATA_PATH, _WORKER_QUALITY_ARGS
    _WORKER_SOURCE_NAMES = tuple(source_names)
    _WORKER_RUN_DATA_PATH = run_data_path
    _WORKER_QUALITY_ARGS = quality_args


def _candidate_rows_for_timepoint(embryo_name, timepoint, source_paths, source_names,
                                  run_data_path, quality_args):
    raw_memb, raw_memb_path, raw_warnings = load_raw_memb_for_candidate(
        run_data_path,
        embryo_name,
        timepoint,
    )
    rows = []
    for source in source_names:
        source_path = source_paths.get(source)
        if not source_path:
            continue
        row = _candidate_row(
            embryo_name,
            timepoint,
            source,
            source_path,
            raw_memb,
            raw_memb_path,
            quality_args,
        )
        row["warnings"].extend(raw_warnings)
        rows.append(row)
    return embryo_name, int(timepoint), rows


def _candidate_worker_job(job):
    embryo_name, timepoint, source_paths = job
    return _candidate_rows_for_timepoint(
        embryo_name,
        timepoint,
        source_paths,
        _WORKER_SOURCE_NAMES,
        _WORKER_RUN_DATA_PATH,
        _WORKER_QUALITY_ARGS,
    )


def _collect_candidate_rows_for_jobs(jobs, source_names, run_data_path, quality_args, workers,
                                     progress_label=None, progress_interval=10,
                                     start_method=None):
    if not jobs:
        return []

    workers = max(1, min(int(workers), len(jobs)))
    progress_interval = max(1, int(progress_interval))
    plain_quality_args = _as_plain_value(quality_args or {})
    candidate_rows = []

    def _record_progress(completed):
        if progress_label and (completed % progress_interval == 0 or completed == len(jobs)):
            print("  scored {} {}/{} timepoints".format(progress_label, completed, len(jobs)), flush=True)

    if workers <= 1:
        for completed, job in enumerate(jobs, start=1):
            _, _, rows = _candidate_rows_for_timepoint(
                job[0],
                job[1],
                job[2],
                source_names,
                run_data_path,
                plain_quality_args,
            )
            candidate_rows.extend(rows)
            _record_progress(completed)
        return candidate_rows

    ctx = mp.get_context(start_method) if start_method else mp.get_context()
    with ctx.Pool(
            processes=workers,
            initializer=_init_candidate_worker,
            initargs=(source_names, run_data_path, plain_quality_args)) as pool:
        for completed, (_, _, rows) in enumerate(
                pool.imap_unordered(_candidate_worker_job, jobs, chunksize=1),
                start=1):
            candidate_rows.extend(rows)
            _record_progress(completed)
    return candidate_rows


def _mix_output_score_policy(
        dmfnet_map,
        tunetr_map,
        output_root,
        decision_csv_path,
        run_data_path,
        quality_args,
        allow_single_source_blend_fallback):
    all_keys = sorted(set(dmfnet_map.keys()) | set(tunetr_map.keys()))
    rows_by_embryo = defaultdict(list)
    missing_messages = []

    for embryo_name, timepoint in all_keys:
        dmfnet_path = dmfnet_map.get((embryo_name, timepoint))
        tunetr_path = tunetr_map.get((embryo_name, timepoint))
        if not dmfnet_path or not tunetr_path:
            missing = "DMFNet" if not dmfnet_path else "TUNETr"
            message = "{} source missing for {}_{:03d}".format(missing, embryo_name, timepoint)
            if not allow_single_source_blend_fallback:
                missing_messages.append(message)
                continue
        raw_memb, raw_memb_path, raw_warnings = load_raw_memb_for_candidate(run_data_path, embryo_name, timepoint)
        if dmfnet_path:
            row = _candidate_row(embryo_name, timepoint, "dmfnet", dmfnet_path, raw_memb, raw_memb_path, quality_args)
            row["warnings"].extend(raw_warnings)
            rows_by_embryo[embryo_name].append(row)
        if tunetr_path:
            row = _candidate_row(embryo_name, timepoint, "tunetr", tunetr_path, raw_memb, raw_memb_path, quality_args)
            row["warnings"].extend(raw_warnings)
            rows_by_embryo[embryo_name].append(row)

    if missing_messages:
        raise FileNotFoundError("; ".join(missing_messages[:10]))

    decision_rows = []
    summary = {
        "processed": 0,
        "dmfnet": 0,
        "tunetr": 0,
        "blend": 0,
        "fallback": 0,
        "decision_csv_path": decision_csv_path,
    }

    for embryo_name in sorted(rows_by_embryo):
        candidate_rows = score_candidates_for_embryo(rows_by_embryo[embryo_name], args=quality_args)
        decisions = choose_sources_for_embryo(candidate_rows, args=quality_args, sources=LEGACY_SOURCES)
        rows_by_key_source = {
            (row["timepoint"], row["source"]): row
            for row in candidate_rows
        }
        timepoints = sorted({row["timepoint"] for row in candidate_rows})

        for timepoint in timepoints:
            decision = decisions[timepoint]
            dmfnet_row = rows_by_key_source.get((timepoint, "dmfnet"))
            tunetr_row = rows_by_key_source.get((timepoint, "tunetr"))
            dmfnet_path = dmfnet_row["path"] if dmfnet_row else None
            tunetr_path = tunetr_row["path"] if tunetr_row else None
            tunetr_weight = float(decision["tunetr_weight"])
            mixed_arr, source_name, mix_warnings = _mix_arrays(
                dmfnet_path,
                tunetr_path,
                tunetr_weight,
                allow_single_source_blend_fallback=allow_single_source_blend_fallback,
            )
            if decision["source"] == "blend" and source_name == "blend":
                final_source_name = "blend"
            elif source_name.endswith("fallback"):
                final_source_name = source_name
            else:
                final_source_name = decision["winner_source"]

            save_path = os.path.join(
                output_root,
                embryo_name,
                "SegMemb",
                "{}_{:03d}_segMemb.nii.gz".format(embryo_name, timepoint),
            )
            nib_save(np.rint(mixed_arr).astype(np.int16), save_path)
            _update_summary(summary, final_source_name)

            warnings = []
            raw_memb_path = ""
            for row in (dmfnet_row, tunetr_row):
                if row:
                    warnings.extend(row.get("warnings", []))
                    raw_memb_path = row.get("raw_memb_path", raw_memb_path)
            warnings.extend(mix_warnings)

            decision_row = {
                "embryo": embryo_name,
                "timepoint": "{:03d}".format(timepoint),
                "adaptive_policy": "output_score",
                "tunetr_weight": "{:.6f}".format(tunetr_weight),
                "source": final_source_name,
                "winner_source": decision["winner_source"],
                "dmfnet_score": _format_metric(decision.get("dmfnet_score")),
                "tunetr_score": _format_metric(decision.get("tunetr_score")),
                "score_margin": _format_metric(decision.get("score_margin")),
                "raw_memb_path": raw_memb_path,
                "dmfnet_path": dmfnet_path or "",
                "tunetr_path": tunetr_path or "",
                "output_path": save_path,
                "warning": "; ".join(sorted(set(warnings))),
            }
            for source, row in (("dmfnet", dmfnet_row), ("tunetr", tunetr_row)):
                metrics = row.get("metrics", {}) if row else {}
                decision_row["{}_weight".format(source)] = _format_metric(decision.get("weights", {}).get(source))
                for metric_name in METRIC_COLUMNS:
                    decision_row["{}_{}".format(source, metric_name)] = _format_metric(metrics.get(metric_name))
            decision_rows.append(decision_row)

    _save_decision_csv(decision_csv_path, decision_rows, source_names=LEGACY_SOURCES)
    return summary


def _normalize_source_roots(source_roots, source_names=None):
    if isinstance(source_roots, dict):
        names = list(source_names or source_roots.keys())
        return [(name, source_roots[name]) for name in names]

    normalized = []
    for item in source_roots:
        if isinstance(item, dict):
            normalized.append((item["name"], item["root"]))
        else:
            normalized.append((item[0], item[1]))
    if source_names:
        roots_by_name = dict(normalized)
        return [(name, roots_by_name[name]) for name in source_names]
    return normalized


def _output_path_for_key(output_root, embryo_name, timepoint):
    return os.path.join(
        output_root,
        embryo_name,
        "SegMemb",
        "{}_{:03d}_segMemb.nii.gz".format(embryo_name, int(timepoint)),
    )


def _read_decision_csv(decision_csv_path):
    if not decision_csv_path or not os.path.exists(decision_csv_path):
        return []
    with open(decision_csv_path, newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def _update_summary_from_decision_rows(summary, decision_rows):
    for decision_row in decision_rows:
        source_name = decision_row.get("source", "")
        if source_name:
            _update_summary(summary, source_name)


def _write_multi_source_embryo_outputs(
        embryo_name,
        candidate_rows,
        output_root,
        source_names,
        quality_args,
        progress_interval=25):
    candidate_rows = score_candidates_for_embryo(candidate_rows, args=quality_args)
    decisions = choose_sources_for_embryo(candidate_rows, args=quality_args, sources=source_names)
    rows_by_key_source = {
        (row["timepoint"], row["source"]): row
        for row in candidate_rows
    }
    timepoints = sorted({row["timepoint"] for row in candidate_rows})
    decision_rows = []
    progress_interval = max(1, int(progress_interval))

    for index, timepoint in enumerate(timepoints, start=1):
        decision = decisions[timepoint]
        source_rows_by_name = {
            source: rows_by_key_source.get((timepoint, source))
            for source in source_names
            if rows_by_key_source.get((timepoint, source)) is not None
        }
        mixed_arr, source_name, mix_warnings = _mix_weighted_source_rows(
            source_rows_by_name,
            decision.get("weights", {}),
            quality_args=quality_args,
        )
        if decision["source"] == "blend" and source_name == "blend":
            final_source_name = "blend"
        elif source_name.endswith("fallback"):
            final_source_name = source_name
        else:
            final_source_name = decision["winner_source"]

        save_path = _output_path_for_key(output_root, embryo_name, timepoint)
        nib_save(np.rint(mixed_arr).astype(np.int16), save_path)

        weights = decision.get("weights", {})
        warnings = []
        raw_memb_path = ""
        decision_row = {
            "embryo": embryo_name,
            "timepoint": "{:03d}".format(timepoint),
            "adaptive_policy": "output_score",
            "source": final_source_name,
            "winner_source": decision["winner_source"],
            "score_margin": _format_metric(decision.get("score_margin")),
            "source_weights": ";".join(
                "{}:{:.6f}".format(source, float(weights.get(source, 0.0)))
                for source in source_names
            ),
            "output_path": save_path,
        }

        for source in source_names:
            row = source_rows_by_name.get(source)
            decision_row["{}_score".format(source)] = _format_metric(
                decision.get("{}_score".format(source))
            )
            decision_row["{}_weight".format(source)] = _format_metric(weights.get(source, 0.0))
            decision_row["{}_path".format(source)] = row["path"] if row else ""
            if row:
                warnings.extend(row.get("warnings", []))
                raw_memb_path = row.get("raw_memb_path", raw_memb_path)
                metrics = row.get("metrics", {})
            else:
                metrics = {}
            for metric_name in METRIC_COLUMNS:
                decision_row["{}_{}".format(source, metric_name)] = _format_metric(metrics.get(metric_name))

        warnings.extend(mix_warnings)
        decision_row["raw_memb_path"] = raw_memb_path
        decision_row["warning"] = "; ".join(sorted(set(warnings)))
        if "tunetr" in source_names:
            decision_row["tunetr_weight"] = _format_metric(weights.get("tunetr", 0.0))
        decision_rows.append(decision_row)

        if index % progress_interval == 0 or index == len(timepoints):
            print("  wrote {} {}/{} final SegMemb".format(
                embryo_name,
                index,
                len(timepoints),
            ), flush=True)

    return decision_rows


def _mix_multi_source_output_score_policy(
        source_maps,
        source_names,
        output_root,
        decision_csv_path,
        run_data_path,
        quality_args,
        allow_single_source_blend_fallback):
    all_keys = set()
    for source_map in source_maps.values():
        all_keys.update(source_map.keys())
    all_keys = sorted(all_keys)

    keys_by_embryo = defaultdict(list)
    missing_messages = []
    for embryo_name, timepoint in all_keys:
        source_paths = {
            source: source_maps.get(source, {}).get((embryo_name, timepoint))
            for source in source_names
        }
        missing_sources = [
            source for source in source_names
            if not source_paths.get(source)
        ]
        if missing_sources and not allow_single_source_blend_fallback:
            missing_messages.append(
                "{} missing for {}_{:03d}".format(
                    ",".join(missing_sources), embryo_name, timepoint
                )
            )
            continue
        keys_by_embryo[embryo_name].append((timepoint, source_paths))

    if missing_messages:
        raise FileNotFoundError("; ".join(missing_messages[:10]))

    decision_rows = []
    summary = {
        "processed": 0,
        "dmfnet": 0,
        "tunetr": 0,
        "blend": 0,
        "fallback": 0,
        "decision_csv_path": decision_csv_path,
        "source_counts": {source: 0 for source in source_names},
    }

    mix_workers = _get_int_arg(quality_args, "adaptive_mix_workers", 1)
    start_method = _get_arg(quality_args, "adaptive_mix_start_method", None)
    progress_interval = _get_int_arg(quality_args, "adaptive_progress_interval", 10)
    write_progress_interval = _get_int_arg(quality_args, "adaptive_write_progress_interval", 25)
    skip_existing = _get_bool_arg(quality_args, "skip_existing_adaptive_memb", False)
    per_embryo_csv = _get_bool_arg(quality_args, "adaptive_per_embryo_decision_csv", False)

    for embryo_name in sorted(keys_by_embryo):
        timepoint_items = sorted(keys_by_embryo[embryo_name], key=lambda item: int(item[0]))
        timepoints = [timepoint for timepoint, _ in timepoint_items]
        expected_paths = [
            _output_path_for_key(output_root, embryo_name, timepoint)
            for timepoint in timepoints
        ]
        embryo_csv_path = os.path.join(
            output_root,
            "adaptive_decisions_{}.csv".format(embryo_name),
        )
        if skip_existing and all(os.path.exists(path) for path in expected_paths):
            if per_embryo_csv and os.path.exists(embryo_csv_path):
                embryo_rows = _read_decision_csv(embryo_csv_path)
                decision_rows.extend(embryo_rows)
                _update_summary_from_decision_rows(summary, embryo_rows)
                print("Skipping {}: {} final SegMemb already present".format(
                    embryo_name,
                    len(expected_paths),
                ), flush=True)
                continue
            if not per_embryo_csv:
                print("Skipping output writes is disabled because no per-embryo decision CSV exists for {}".format(
                    embryo_name,
                ), flush=True)

        jobs = [
            (embryo_name, timepoint, source_paths)
            for timepoint, source_paths in timepoint_items
        ]
        print("Scoring {}: {} timepoints with {} worker(s)".format(
            embryo_name,
            len(jobs),
            max(1, min(int(mix_workers), len(jobs))),
        ), flush=True)
        candidate_rows = _collect_candidate_rows_for_jobs(
            jobs,
            source_names=source_names,
            run_data_path=run_data_path,
            quality_args=quality_args,
            workers=mix_workers,
            progress_label=embryo_name,
            progress_interval=progress_interval,
            start_method=start_method,
        )
        print("Selecting/fusing {}".format(embryo_name), flush=True)
        embryo_rows = _write_multi_source_embryo_outputs(
            embryo_name,
            candidate_rows,
            output_root,
            source_names,
            quality_args,
            progress_interval=write_progress_interval,
        )
        decision_rows.extend(embryo_rows)
        _update_summary_from_decision_rows(summary, embryo_rows)
        if per_embryo_csv:
            _save_decision_csv(embryo_csv_path, embryo_rows, source_names=source_names)
            decision_rows.sort(key=lambda row: (row.get("embryo", ""), int(row.get("timepoint") or 0)))
            _save_decision_csv(decision_csv_path, decision_rows, source_names=source_names)

    decision_rows.sort(key=lambda row: (row.get("embryo", ""), int(row.get("timepoint") or 0)))
    _save_decision_csv(decision_csv_path, decision_rows, source_names=source_names)
    return summary


def mix_adaptive_seg_memb(
        dmfnet_root=None,
        tunetr_root=None,
        output_root=None,
        embryo_names=None,
        blend_start=100,
        blend_end=100,
        decision_csv_path=None,
        timepoint_min=None,
        timepoint_max=None,
        allow_single_source_blend_fallback=False,
        adaptive_policy="timepoint",
        run_data_path=None,
        quality_args=None,
        source_roots=None,
        source_names=None):
    """Mix SegMemb outputs into one adaptive output tree.

    Source files are expected under <root>/<embryo>/SegMemb/<embryo>_<tp>_segMemb.nii.gz.
    The historical DMFNet/TUNETr two-source API is still supported. New callers can
    pass ``source_roots`` and ``source_names`` to score/select/fuse any number of
    SegMemb sources.
    """
    if not output_root:
        raise ValueError("output_root is required")

    adaptive_policy = str(adaptive_policy or _get_arg(quality_args, "adaptive_policy", "timepoint")).lower()
    if decision_csv_path is None:
        decision_csv_path = os.path.join(output_root, "adaptive_decisions.csv")

    if source_roots is not None:
        normalized_sources = _normalize_source_roots(source_roots, source_names=source_names)
        source_names = [name for name, _ in normalized_sources]
        if not source_names:
            raise ValueError("source_roots must contain at least one source")
        source_maps = {
            name: _build_prediction_map(
                root,
                embryo_names=embryo_names,
                timepoint_min=timepoint_min,
                timepoint_max=timepoint_max,
            )
            for name, root in normalized_sources
        }
        if not any(source_maps[name] for name in source_names):
            raise FileNotFoundError(
                "No SegMemb files found under adaptive source roots: {}".format(
                    ", ".join("{}={}".format(name, root) for name, root in normalized_sources)
                )
            )
        if adaptive_policy not in ("output_score", "score", "quality", "auto"):
            raise ValueError("Multi-source adaptive SegMemb requires adaptive_policy: output_score")
        return _mix_multi_source_output_score_policy(
            source_maps=source_maps,
            source_names=source_names,
            output_root=output_root,
            decision_csv_path=decision_csv_path,
            run_data_path=run_data_path,
            quality_args=quality_args,
            allow_single_source_blend_fallback=allow_single_source_blend_fallback,
        )

    if not dmfnet_root:
        raise ValueError("dmfnet_root is required")
    if not tunetr_root:
        raise ValueError("tunetr_root is required")

    dmfnet_map = _build_prediction_map(
        dmfnet_root,
        embryo_names=embryo_names,
        timepoint_min=timepoint_min,
        timepoint_max=timepoint_max,
    )
    tunetr_map = _build_prediction_map(
        tunetr_root,
        embryo_names=embryo_names,
        timepoint_min=timepoint_min,
        timepoint_max=timepoint_max,
    )
    if not (set(dmfnet_map.keys()) | set(tunetr_map.keys())):
        raise FileNotFoundError(
            "No SegMemb files found under DMFNet root `{}` or TUNETr root `{}`".format(
                dmfnet_root, tunetr_root
            )
        )

    if adaptive_policy in ("output_score", "score", "quality", "auto"):
        return _mix_output_score_policy(
            dmfnet_map=dmfnet_map,
            tunetr_map=tunetr_map,
            output_root=output_root,
            decision_csv_path=decision_csv_path,
            run_data_path=run_data_path,
            quality_args=quality_args,
            allow_single_source_blend_fallback=allow_single_source_blend_fallback,
        )
    if adaptive_policy not in ("timepoint", "transition", "blend"):
        raise ValueError("Unsupported adaptive_policy `{}`".format(adaptive_policy))

    return _mix_timepoint_policy(
        dmfnet_map=dmfnet_map,
        tunetr_map=tunetr_map,
        output_root=output_root,
        blend_start=blend_start,
        blend_end=blend_end,
        decision_csv_path=decision_csv_path,
        allow_single_source_blend_fallback=allow_single_source_blend_fallback,
    )
