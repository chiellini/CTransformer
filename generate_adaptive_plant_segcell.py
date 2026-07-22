#!/usr/bin/env python3
"""Plant-specific adaptive SegCell generation from Arabidopsis SegMemb.

The original embryo post-processing removes labels touching the volume boundary and
uses parameters tuned for C. elegans embryos. Plant tissue often fills/crosses the
field of view, so this script keeps border cells, derives a tissue envelope from
raw/SegMemb wall signal, and adapts the membrane threshold per sample.

Outputs are written to SegCell_AdaptivePlant/ so GT SegCell/, SegCell_Pred/, and
SegCell_Full/ are left untouched.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage.filters import threshold_multiotsu, threshold_otsu
from skimage.segmentation import watershed


REPO_ROOT = Path(__file__).resolve().parent
DATA_ROOT = REPO_ROOT / "DataSource" / "Other Oganism Datasets"
ARABIDOPSIS_OUTPUT = DATA_ROOT / "Arabidopsis_RunDataset_Output" / "ArabidopsisEmb"
ARABIDOPSIS_RUN = DATA_ROOT / "Arabidopsis_RunDataset" / "ArabidopsisEmb"


DEFAULT_CONFIG = {
    "segmemb_dir": ARABIDOPSIS_OUTPUT / "SegMemb",
    "rawmemb_dir": ARABIDOPSIS_RUN / "RawMemb",
    "output_dir": ARABIDOPSIS_OUTPUT / "SegCell_AdaptivePlant",
    "decision_csv": ARABIDOPSIS_OUTPUT / "SegCell_AdaptivePlant" / "adaptive_plant_decisions.csv",
    "pattern": "ArabidopsisEmb_*_segMemb.nii.gz",
}


def out_name_from_segmemb(path: Path) -> str:
    return path.name.replace("_segMemb.nii.gz", "_segCell.nii.gz")


def raw_path_from_segmemb(segmemb_path: Path, rawmemb_dir: Path) -> Path:
    return rawmemb_dir / segmemb_path.name.replace("_segMemb.nii.gz", "_rawMemb.nii.gz")


def robust_normalize(volume: np.ndarray, p_low: float = 1.0, p_high: float = 99.0) -> np.ndarray:
    volume = np.asarray(volume, dtype=np.float32)
    finite = volume[np.isfinite(volume)]
    if finite.size == 0:
        return np.zeros(volume.shape, dtype=np.float32)
    low, high = np.percentile(finite, [p_low, p_high])
    if high <= low:
        return np.zeros(volume.shape, dtype=np.float32)
    return np.clip((volume - low) / (high - low), 0.0, 1.0).astype(np.float32)


def clip01(value: float) -> float:
    if not np.isfinite(value):
        return 0.0
    return float(max(0.0, min(1.0, value)))


def triangular_score(value: float, min_value: float, target_value: float, max_value: float) -> float:
    if value <= min_value or value >= max_value:
        return 0.0
    if value == target_value:
        return 1.0
    if value < target_value:
        return clip01((value - min_value) / max(target_value - min_value, 1e-8))
    return clip01((max_value - value) / max(max_value - target_value, 1e-8))


def candidate_thresholds(segmemb: np.ndarray, fixed_threshold: float) -> List[Tuple[str, float]]:
    finite = segmemb[np.isfinite(segmemb)]
    candidates: List[Tuple[str, float]] = [("fixed", float(fixed_threshold))]
    if finite.size == 0:
        return candidates

    for percentile in (70, 72.5, 75, 77.5, 80):
        candidates.append((f"p{percentile:g}", float(np.percentile(finite, percentile))))

    try:
        candidates.append(("otsu", float(threshold_otsu(finite))))
    except Exception:
        pass
    try:
        multi = threshold_multiotsu(finite, classes=3)
        candidates.append(("multiotsu_upper", float(multi[1])))
    except Exception:
        pass

    deduped: List[Tuple[str, float]] = []
    seen = set()
    for name, threshold in candidates:
        threshold = float(max(float(finite.min()), min(float(finite.max()), threshold)))
        key = int(round(threshold))
        if key in seen:
            continue
        seen.add(key)
        deduped.append((name, threshold))
    return deduped


def fill_holes_by_slice(mask: np.ndarray, close_xy: int = 3) -> np.ndarray:
    structure = np.ones((close_xy, close_xy), dtype=bool)
    filled = np.zeros(mask.shape, dtype=bool)
    for z in range(mask.shape[0]):
        plane = ndimage.binary_closing(mask[z], structure=structure)
        filled[z] = ndimage.binary_fill_holes(plane)
    return filled


def build_tissue_mask(segmemb: np.ndarray, rawmemb: Optional[np.ndarray], membrane_mask: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    """Build a plant tissue envelope while preserving valid border cells.

    The mask is intentionally conservative: it fills closed wall networks but does
    not delete every label touching the image boundary, which is harmful for plant
    samples cropped through tissue.
    """
    wall_seed = ndimage.binary_closing(membrane_mask, structure=np.ones((1, 3, 3), dtype=bool))

    raw_wall = None
    if rawmemb is not None and tuple(rawmemb.shape) == tuple(segmemb.shape):
        raw = np.asarray(rawmemb, dtype=np.float32)
        finite = raw[np.isfinite(raw)]
        if finite.size:
            try:
                raw_thr = float(threshold_otsu(finite))
            except Exception:
                raw_thr = float(np.percentile(finite, 70))
            raw_wall = raw > raw_thr
            wall_seed = np.logical_or(wall_seed, raw_wall)

    filled_xy = fill_holes_by_slice(wall_seed, close_xy=3)
    filled_3d = ndimage.binary_fill_holes(ndimage.binary_closing(wall_seed, structure=np.ones((3, 3, 3), dtype=bool)))
    tissue_mask = np.logical_or(filled_xy, filled_3d)

    # Keep the envelope from exploding to the whole volume. If filling is too
    # permissive, fall back to the slice-wise envelope; if it is too tiny, use the
    # membrane complement as a safe fallback.
    tissue_fraction = float(tissue_mask.mean())
    if tissue_fraction > 0.90:
        tissue_mask = filled_xy
        tissue_fraction = float(tissue_mask.mean())
    if tissue_fraction < 0.05:
        tissue_mask = np.logical_not(membrane_mask)
        tissue_fraction = float(tissue_mask.mean())

    return tissue_mask.astype(bool, copy=False), {
        "tissue_fraction": tissue_fraction,
        "raw_wall_fraction": float(raw_wall.mean()) if raw_wall is not None else math.nan,
    }


def score_threshold(
    segmemb: np.ndarray,
    rawmemb: Optional[np.ndarray],
    threshold: float,
    *,
    target_membrane_fraction: float,
    min_membrane_fraction: float,
    max_membrane_fraction: float,
    target_cell_fraction: float,
) -> Tuple[float, Dict[str, float]]:
    membrane_mask = segmemb > threshold
    membrane_fraction = float(membrane_mask.mean())
    membrane_score = triangular_score(
        membrane_fraction,
        min_membrane_fraction,
        target_membrane_fraction,
        max_membrane_fraction,
    )

    tissue_mask, tissue_metrics = build_tissue_mask(segmemb, rawmemb, membrane_mask)
    cell_mask = np.logical_and(tissue_mask, np.logical_not(membrane_mask))
    cell_fraction = float(cell_mask.mean())
    cell_fraction_score = triangular_score(cell_fraction, 0.15, target_cell_fraction, 0.80)

    raw_alignment = 0.0
    raw_alignment_score = 0.5
    if rawmemb is not None and tuple(rawmemb.shape) == tuple(segmemb.shape):
        raw_norm = robust_normalize(rawmemb)
        if membrane_mask.any() and np.logical_not(membrane_mask).any():
            raw_alignment = float(raw_norm[membrane_mask].mean() - raw_norm[np.logical_not(membrane_mask)].mean())
            raw_alignment_score = clip01((raw_alignment + 0.05) / 0.35)

    score = 0.45 * membrane_score + 0.35 * raw_alignment_score + 0.20 * cell_fraction_score
    metrics = {
        "threshold": float(threshold),
        "membrane_fraction": membrane_fraction,
        "membrane_score": membrane_score,
        "cell_fraction": cell_fraction,
        "cell_fraction_score": cell_fraction_score,
        "raw_alignment": raw_alignment,
        "raw_alignment_score": raw_alignment_score,
        **tissue_metrics,
        "threshold_score": float(score),
    }
    return float(score), metrics


def choose_adaptive_threshold(
    segmemb: np.ndarray,
    rawmemb: Optional[np.ndarray],
    *,
    fixed_threshold: float,
    target_membrane_fraction: float,
    min_membrane_fraction: float,
    max_membrane_fraction: float,
    target_cell_fraction: float,
) -> Tuple[str, float, Dict[str, float], List[Dict[str, float]]]:
    scored: List[Dict[str, float]] = []
    best_name = "fixed"
    best_threshold = fixed_threshold
    best_score = -1.0
    best_metrics: Dict[str, float] = {}
    for name, threshold in candidate_thresholds(segmemb, fixed_threshold):
        score, metrics = score_threshold(
            segmemb,
            rawmemb,
            threshold,
            target_membrane_fraction=target_membrane_fraction,
            min_membrane_fraction=min_membrane_fraction,
            max_membrane_fraction=max_membrane_fraction,
            target_cell_fraction=target_cell_fraction,
        )
        row = {"candidate": name, **metrics}
        scored.append(row)
        if score > best_score:
            best_name = name
            best_threshold = threshold
            best_score = score
            best_metrics = metrics
    return best_name, float(best_threshold), best_metrics, scored


def remove_small_labels(labels: np.ndarray, min_size: int) -> np.ndarray:
    if min_size <= 1 or labels.max() == 0:
        return labels
    counts = np.bincount(labels.ravel())
    remove = np.where(counts < min_size)[0]
    remove = remove[remove != 0]
    if len(remove):
        labels[np.isin(labels, remove)] = 0
    return labels


def relabel_sequential(labels: np.ndarray) -> np.ndarray:
    unique = np.unique(labels)
    unique = unique[unique != 0]
    dtype = np.uint16 if len(unique) < 65535 else np.uint32
    out = np.zeros(labels.shape, dtype=dtype)
    for new_label, old_label in enumerate(unique, start=1):
        out[labels == old_label] = new_label
    return out


def segment_one(
    segmemb_path: Path,
    rawmemb_path: Optional[Path],
    output_path: Path,
    *,
    fixed_threshold: float,
    target_membrane_fraction: float,
    min_membrane_fraction: float,
    max_membrane_fraction: float,
    target_cell_fraction: float,
    min_distance: int,
    min_size: int,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    img = nib.load(str(segmemb_path))
    segmemb = np.asanyarray(img.dataobj).astype(np.float32)

    rawmemb = None
    raw_status = "missing"
    if rawmemb_path is not None and rawmemb_path.exists():
        rawmemb = np.asanyarray(nib.load(str(rawmemb_path)).dataobj).astype(np.float32)
        raw_status = "available" if tuple(rawmemb.shape) == tuple(segmemb.shape) else "shape_mismatch"

    chosen_name, threshold, threshold_metrics, scored_candidates = choose_adaptive_threshold(
        segmemb,
        rawmemb if raw_status == "available" else None,
        fixed_threshold=fixed_threshold,
        target_membrane_fraction=target_membrane_fraction,
        min_membrane_fraction=min_membrane_fraction,
        max_membrane_fraction=max_membrane_fraction,
        target_cell_fraction=target_cell_fraction,
    )

    membrane_mask = segmemb > threshold
    tissue_mask, tissue_metrics = build_tissue_mask(segmemb, rawmemb if raw_status == "available" else None, membrane_mask)
    cell_mask = np.logical_and(tissue_mask, np.logical_not(membrane_mask))
    cell_mask = ndimage.binary_opening(cell_mask, structure=np.ones((2, 2, 2), dtype=bool))
    cell_mask = ndimage.binary_closing(cell_mask, structure=np.ones((2, 2, 2), dtype=bool))

    distance = ndimage.distance_transform_edt(cell_mask)
    coords = peak_local_max(
        distance,
        labels=cell_mask.astype(np.uint8),
        min_distance=min_distance,
        exclude_border=False,
    )

    markers = np.zeros(segmemb.shape, dtype=np.int32)
    if coords.size:
        markers[tuple(coords.T)] = np.arange(1, coords.shape[0] + 1, dtype=np.int32)
        markers = ndimage.label(markers > 0)[0]
    else:
        markers = ndimage.label(cell_mask)[0]

    labels = watershed(-distance, markers=markers, mask=cell_mask, watershed_line=True)
    labels = remove_small_labels(labels.astype(np.int32, copy=False), min_size=min_size)
    labels = relabel_sequential(labels)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(labels, img.affine, img.header), str(output_path))

    decision = {
        "sample": segmemb_path.name.replace("_segMemb.nii.gz", ""),
        "segmemb_path": str(segmemb_path),
        "rawmemb_path": str(rawmemb_path or ""),
        "raw_status": raw_status,
        "output_path": str(output_path),
        "chosen_candidate": chosen_name,
        "chosen_threshold": threshold,
        "min_distance": int(min_distance),
        "min_size": int(min_size),
        "seed_count": int(markers.max()),
        "label_count": int(labels.max()),
        "foreground_voxels": int((labels > 0).sum()),
        "shape": "x".join(str(int(x)) for x in labels.shape),
        **threshold_metrics,
        **{f"final_{key}": value for key, value in tissue_metrics.items()},
    }

    candidate_rows = []
    for candidate in scored_candidates:
        candidate_rows.append({
            "sample": decision["sample"],
            "segmemb_path": str(segmemb_path),
            "candidate": candidate["candidate"],
            **candidate,
        })
    return decision, candidate_rows


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate plant-adaptive Arabidopsis SegCell from SegMemb")
    parser.add_argument("--segmemb-dir", type=Path, default=DEFAULT_CONFIG["segmemb_dir"])
    parser.add_argument("--rawmemb-dir", type=Path, default=DEFAULT_CONFIG["rawmemb_dir"])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CONFIG["output_dir"])
    parser.add_argument("--decision-csv", type=Path, default=DEFAULT_CONFIG["decision_csv"])
    parser.add_argument("--pattern", default=DEFAULT_CONFIG["pattern"])
    parser.add_argument("--force", action="store_true", help="Overwrite existing adaptive plant SegCell files")
    parser.add_argument("--fixed-threshold", type=float, default=204.0)
    parser.add_argument("--target-membrane-fraction", type=float, default=0.28)
    parser.add_argument("--min-membrane-fraction", type=float, default=0.12)
    parser.add_argument("--max-membrane-fraction", type=float, default=0.50)
    parser.add_argument("--target-cell-fraction", type=float, default=0.50)
    parser.add_argument("--min-distance", type=int, default=7)
    parser.add_argument("--min-size", type=int, default=300)
    args = parser.parse_args()

    files = sorted(args.segmemb_dir.glob(args.pattern))
    print("Arabidopsis adaptive plant post-processing")
    print(f"  input:  {args.segmemb_dir}")
    print(f"  raw:    {args.rawmemb_dir}")
    print(f"  output: {args.output_dir}")
    print(f"  files:  {len(files)}")
    print(
        "  adaptive threshold: "
        f"target_membrane_fraction={args.target_membrane_fraction}, "
        f"target_cell_fraction={args.target_cell_fraction}, "
        f"min_distance={args.min_distance}, min_size={args.min_size}"
    )

    decisions: List[Dict[str, object]] = []
    candidate_rows: List[Dict[str, object]] = []
    skipped = 0
    for idx, segmemb_path in enumerate(files, start=1):
        output_path = args.output_dir / out_name_from_segmemb(segmemb_path)
        if output_path.exists() and not args.force:
            skipped += 1
            continue
        rawmemb_path = raw_path_from_segmemb(segmemb_path, args.rawmemb_dir)
        decision, candidates = segment_one(
            segmemb_path,
            rawmemb_path,
            output_path,
            fixed_threshold=args.fixed_threshold,
            target_membrane_fraction=args.target_membrane_fraction,
            min_membrane_fraction=args.min_membrane_fraction,
            max_membrane_fraction=args.max_membrane_fraction,
            target_cell_fraction=args.target_cell_fraction,
            min_distance=args.min_distance,
            min_size=args.min_size,
        )
        decisions.append(decision)
        candidate_rows.extend(candidates)
        print(
            f"  {idx:03d}/{len(files):03d} {output_path.name}: "
            f"threshold={decision['chosen_threshold']:.2f} ({decision['chosen_candidate']}), "
            f"seeds={decision['seed_count']}, labels={decision['label_count']}, "
            f"fg={decision['foreground_voxels']}"
        )

    write_csv(args.decision_csv, decisions)
    write_csv(args.decision_csv.with_name("adaptive_plant_threshold_candidates.csv"), candidate_rows)
    print(f"  done={len(decisions)}, skipped={skipped}, files_on_disk={len(list(args.output_dir.glob('*_segCell.nii.gz')))}")
    print(f"  decisions: {args.decision_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
