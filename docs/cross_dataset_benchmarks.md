# Cross-dataset Validation Targets

This document records the first practical validation targets for the refactored workflow.

## 1. C. elegans Baseline

Use the current repository and official CTransformer data package as regression baseline.

- Source: `https://doi.org/10.6084/m9.figshare.27085657`
- Local baseline roots:
  - `DataSource/TrainingandEvaluation/training`
  - `DataSource/TrainingandEvaluation/evaluation`
  - `DataSource/RunningDataset`
- Main metrics:
  - membrane binary Dice/IoU
  - cell-instance binary Dice/IoU where GT exists
  - morphology/contact output sanity checks
  - runtime and GPU memory

## 2. Plant Datasets

Preferred source: PlantSeg / OSF.

- OSF project: `https://osf.io/uzq3w/`
- Arabidopsis ovules:
  - raw 3D confocal images
  - curated labels
  - best first external benchmark for segmentation
- Arabidopsis lateral root primordia:
  - 3D+t light-sheet imaging
  - membrane and nuclei channels
  - suitable for segmentation, simple tracking, and intensity quantification
- Adapter:
  - `python -m cellatlas_workflow.cli adapt-plantseg-h5 --input-root <plantseg-h5-root> --output-root <canonical-root>`

## 3. Zebrafish Datasets

Preferred sources:

- Zebrahub imaging and tracking data: `https://zebrahub.sf.czbiohub.org/imaging`
- Ultrack zebrafish datasets and examples:
  - whole embryo nuclear tracking
  - neuromast membrane + nuclei markers

Validation emphasis:

- tracking and centroid table export
- protein/reporter intensity quantification per segmented cell
- membrane contour segmentation only when a membrane channel is available

Adapter:

```bash
python -m cellatlas_workflow.cli adapt-zebrahub-index \
  --input-root <exported-zebrahub-root> \
  --output-root <canonical-root> \
  --sample-id <sample>
```

For full OME-Zarr data, export or materialize channel stacks to NIfTI/TIFF first; the current adapter indexes separated exports conservatively.

## 4. Minimal Benchmark Commands

```bash
# Create manifest from canonical layout
python -m cellatlas_workflow.cli scan-manifest \
  --root <canonical-root> \
  --out <canonical-root>/dataset_manifest.json \
  --organism "Arabidopsis thaliana"

# Generic cell/protein quantification
python -m cellatlas_workflow.cli quantify \
  --manifest <canonical-root>/dataset_manifest.json \
  --out <canonical-root>/quantification/cell_intensity.csv

# Centroid table for tracking adapters
python -m cellatlas_workflow.cli centroid-tracks \
  --manifest <canonical-root>/dataset_manifest.json \
  --out <canonical-root>/tracking/centroids.csv

# Segmentation benchmark when GT exists
python -m cellatlas_workflow.cli benchmark-segmentation \
  --manifest <canonical-root>/dataset_manifest.json \
  --out <canonical-root>/benchmarks/segmentation_metrics.csv \
  --prediction-channel seg_cell \
  --gt-key seg_cell_gt
```

## Current Limitations

- The generic benchmark currently reports binary Dice/IoU. Instance-level AP, TRA/DET, and boundary F1 should be added after target data is downloaded.
- C. elegans identity mapping still requires name dictionary, CD lineage files, and fate table.
- Zebrahub full OME-Zarr decoding is not implemented yet; this first adapter expects exported channels.

