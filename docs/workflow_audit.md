# CellAtlas / CTransformer Workflow Audit

This audit freezes the current repository behavior before introducing a reusable cross-dataset workflow layer.

## Current 1-8 Workflow

| Stage | Entry point | Main input | Main output | Notes |
|---|---|---|---|---|
| 1 | `1_train_segmentation.py` | `TrainingandEvaluation/training` | `ckpts/<net>` | supervised membrane model training |
| 1-4D | `1_4D_train_segmentation.py` | temporal raw membrane/nucleus stacks | `ckpts/<net>` | 4D context training |
| 2.5 | `2_5_validate_segmentation.py` | `TrainingandEvaluation/evaluation` | validation metrics / `OutputData` | membrane and instance validation |
| 3 test | `3_test_segmentation.py` | test layout | `SegMemb` | test-set inference |
| 3 run | `3_run_segmentation.py` | `RunningDataset` style layout | `SegMemb`, optional `SegCell` | main running-set inference |
| 4 | `4_train_topologically.py`, `4_train_enhancement.py` | training data + topology loss inputs | topology-trained checkpoints | topology constrained variants |
| 4 semi | `4_semi_train_segmentation.py` | pseudo labels / running outputs | semi-supervised checkpoints | post-training refinement |
| 5 | `5_validate_semi_supervised_topologically.py` | validation data and checkpoints | threshold/validation results | semi-supervised validation |
| 6 | `6_build_cell_shape_map.py` | `SegCell`, `AnnotatedNuc`, CD lineage files | identity-assigned cell maps | C. elegans name dictionary dependent |
| 7 | `7_cell_morphological_analysis.py` | identity-assigned `SegCell` | volume/surface/contact stats | currently tied to C. elegans naming files |
| 8 | `8_generate_gui_data.py` | raw, identity maps, stats | ITK-SNAP-CVE GUI folders | C. elegans fate dictionary dependent |

## Canonical Layout Used by Existing Code

```text
<dataset_root>/
└─ <embryo_name>/
   ├─ RawMemb/<embryo>_<tp>_rawMemb.nii.gz
   ├─ RawNuc/<embryo>_<tp>_rawNuc.nii.gz
   ├─ AnnotatedNuc/<embryo>_<tp>_annotatedNuc.nii.gz
   ├─ SegMemb/<embryo>_<tp>_segMemb.nii.gz
   └─ SegCell/<embryo>_<tp>_segCell.nii.gz
```

The refactor keeps this layout as the compatibility target and adds a manifest to remove implicit path guessing.

## Local Dataset Snapshot

Observed local data roots:

- `DataSource/TrainingandEvaluation/training`: 71 labeled samples.
- `DataSource/TrainingandEvaluation/evaluation`: 16 labeled samples.
- `DataSource/RunningDataset`: 49 embryo-like folders, thousands of `RawMemb`, `RawNuc`, and `AnnotatedNuc` files.
- `DataSource/SREmbryos`: 2 embryo folders.
- `DataSource/MergedRunningSREmbryos1`: merged two-embryo working dataset.

## Reproducible Baseline Commands

```bash
# Train baseline
python 1_train_segmentation.py -cfg para_config/1_3DUNet_TRAIN.yaml -gpu 0

# Validate baseline
python 2_5_validate_segmentation.py -cfg para_config/2_3DUNet_VALIDATE.yaml -gpu 0

# Running inference and optional SegCell generation
python 3_run_segmentation.py -cfg para_config/3_TUNETr_running_sTUNETr.yaml -gpu 0

# Cell identity reassignment
python 6_build_cell_shape_map.py \
  --embryo_names 170704plc1p1 \
  --segmented_root_path <segmentation-output-root> \
  --annotated_root_path <annotated-root> \
  --name_dictionary_path <name_dictionary.csv> \
  --cell_fate_dictionary <CellFate.xls> \
  --output_saving_path <cell-map-output>

# Morphology/contact statistics
python 7_cell_morphological_analysis.py \
  --embryo_names 170704plc1p1 \
  --cell_identity_assigned_path <cell-map-output> \
  --annotated_root_path <annotated-root> \
  --name_dictionary_path <name_dictionary.csv>

# GUI data
python 8_generate_gui_data.py \
  --embryo_names 170704plc1p1 \
  --cell_identity_assigned_path <cell-map-output> \
  --raw_3d_data_root <raw-root> \
  --name_dictionary_path <name_dictionary.csv>
```

## Hard-coded / Fragile Points

- `6_build_cell_shape_map.py`, `7_cell_morphological_analysis.py`, and `8_generate_gui_data.py` default to local absolute paths and C. elegans name/fate dictionaries.
- `3_run_segmentation.py` requires YAML values for `run_data_path`, `output_data_path`, model, dataset class, and transforms; failures tend to happen late.
- Instance segmentation in `segmentation_utils/ProcessLib.py` assumes nucleus-marker driven watershed for the main C. elegans path.
- Downstream identity mapping is lineage/name dependent and is not directly meaningful for zebrafish or plant data.

## Refactor Principle

The new workflow layer should not remove the old scripts. It should:

1. Generate and validate dataset manifests.
2. Convert external datasets into the canonical layout.
3. Run existing scripts where possible.
4. Provide generic tracking and intensity quantification when C. elegans-specific lineage mapping is unavailable.

