# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

CTransformer: Deep-transformer-based 3D/4D cell membrane segmentation (TUNETr) and downstream cell morphology quantification. Built on PyTorch + MONAI for embryonic cell analysis.

## Environment and commands

```bash
conda activate CellUNetr          # Python 3.9, PyTorch 1.10.1+cu111, MONAI
```

**Key scripts** (numbered workflow):
- `1_train_segmentation.py` — supervised 3D training
- `1_4D_train_segmentation.py` — 4D context training
- `2_5_validate_segmentation.py` — training-time validation
- `3_run_segmentation.py` — inference on running-set (membrane prediction + optional cell segmentation)
- `3_test_segmentation.py` — holdout/test-set inference
- `4_train_topologically.py` — topology-constrained training
- `4_semi_train_segmentation.py` — semi-supervised training
- `5_validate_semi_supervised_topologically.py` — semi-supervised/topology validation
- `6_build_cell_shape_map.py` — cell identity reassignment
- `7_cell_morphological_analysis.py` — morphology/contact statistics
- `8_generate_gui_data.py` — ITK-SNAP-CVE GUI data export
- Scripts 6/7/8 have `_for_app` variants for the `CellAppData` layout.
- `run_cellpose3d_adaptive.py` — optional Cellpose3D backup source for adaptive selection; it runs the vendored method in `adaptive_methods/cellpose3d/` and exports both `SegCell` and pseudo-`SegMemb`.

All training/inference scripts use the same CLI pattern:
```
python <script>.py -cfg para_config/<config>.yaml -gpu 0 [--logging_suffix tag]
```

Downstream scripts (6/7/8) use argparse with explicit `--path` arguments. See `run_commands.txt` for full cookbook.

Cellpose3D backup adaptive flow:
```
python run_cellpose3d_adaptive.py -cfg para_config/3_Cellpose3D_adaptive_backup_running_new6.yaml -gpu 0
python 3_adaptive_segmentation.py -cfg para_config/3_Adaptive5SegMemb_Cellpose3D_backup_new6.yaml -gpu 0 --mix_only
```

## Architecture

### Source modules

| Module | Purpose |
|---|---|
| `networks/` | CNN/transformer backbones: `DMFNet`, `VNet`, `SwinUNETR`, `UNet`, `UNETR`, `ViT`, `ParallelSwinUNETR`, `OriginalSwinUNETR`, `TopoConstraintDMFNet`, `TopoDMFNet`, `MDFNetBin` |
| `data_utils/datasets.py` | Dataset classes: `NiigzTrainDataset`, `NiigzValidateDataset`, `NiigzTestDataset`, `NiigzRunDataset`, `Niigz4DTrainDataset`, `Niigz4DRunDataset`, `NiigzSynthesizedTrainDataset`, `NiigzMembraneEnhancementDataset`, `MemNucEdtTrainDataset` |
| `data_utils/transforms.py` | `Compose`, `RandCrop`, `RandomFlip`, `RandomRotation`, `Pad`, `Resize`, `CenterCrop`, `ContourEDT`, `RandomIntensityChange` |
| `train_utils/criterions.py` | Loss functions: BCE, MSE, MSE-log, Dice, VNet soft dice |
| `train_utils/validation_during_training.py` | Per-epoch validation during training |
| `train_utils/topological_func.py` | Topology-aware loss utilities |
| `segmentation_utils/prediction.py` | `running_seg_memb()`, `testing_seg_memb()`, `validating_seg_memb()`, `testing_multiple_tiler_seg_memb()` |
| `segmentation_utils/instance_segmentation.py` | Membrane-to-cell watershed via multiprocessing (`_run_instance_segmentation_batch`) |
| `segmentation_utils/ProcessLib.py` | `instance_segmentation_watershed()`, `delete_isolate_labels()`, `get_eggshell()` |
| `utils/data_io.py` | `nib_load()`, `nib_save()` (NIfTI I/O wrappers) |
| `lineage_gui_utils/` | Lineage tree, GUI data generation |
| `cellatlas_workflow/` | Newer refactored workflow: `pipeline.py`, `cli.py`, `manifest.py`, `quantification.py`, `adapters.py` |
| `ctransformer/` | Mirror copy of main source tree from a packaged distribution |
| `para_config/parser.py` | YAML config parser used by all training/inference scripts |

### Data layout conventions

Training/evaluation expects:
```
DataSource/TrainingandEvaluation/
  training/{RawMemb, RawNuc, SegMemb}/
  evaluation/{RawMemb, RawNuc, SegMemb, SegNuc, SegCell}/
```

Running/inference expects per-embryo layout:
```
DataSource/RunningDataset/<embryo>/{RawMemb, RawNuc}/
```

Output: `<output_data_path>/<embryo>/{SegMemb, SegCell}/`

### Config system

All training/inference configs are YAML files in `para_config/`. Key fields:
- `net` — model name (must match `networks/__init__.py` export)
- `dataset_name` — dataset class name from `data_utils/datasets.py`
- `trained_model` / `validating_restore_model` — checkpoint paths
- `run_data_path`, `output_data_path`, `train_data_dir`, `valid_data_dir` — data paths
- `is_predict_memb`, `is_segment_cell`, `is_input_nuc_channel` — behavior flags
- GPU parsing supports `-gpu 0`, `-gpu 0,1`, or `-gpu [0,1]`

### Model output format

Models output a single-channel distance map (EDT/regression) at sub-volume resolution. Predictions are resized back to original dimensions, scaled by 256, and saved as `.nii.gz`. Membrane-to-cell conversion uses watershed segmentation.

### Key conventions

- Volume tensor shape: `[Batch, Channel, Depth, Height, Width]` (NIfTI axes transposed from XYZ to ZXY)
- All NIfTI I/O goes through `nib_load()`/`nib_save()` from `utils/data_io.py`
- Membrane ground truth uses Euclidean distance transform (EDT) via `contour_distance()` from `data_utils/augmentations.py`
- SR (super-resolution) datasets use z-downsample factor of 4 during membrane prediction save
