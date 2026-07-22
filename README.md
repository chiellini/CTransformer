# CTransformer

[English](./README.md) | [简体中文](./README_zh.md)

Deep-transformer-based 3D cell membrane tracking with subcellular-resolved molecular quantification.

If you are coming back to rerun the paper/article workflow, start with Sections 3–5 and the command cookbook in `run_commands.txt`.

This repository implements the core CTransformer pipeline, including:
- TUNETr: 3D/4D membrane segmentation with topology-constrained training
- MolQuantifier: cell morphology and contact-interface quantification
- GUI data generation for ITK-SNAP-CVE
- The membrane-to-pseudo-nucleus module `m2nGAN`, maintained in this repository under `m2ngan/`

Manual style and workflow presentation are inspired by CMap: <https://github.com/chiellini/CMap>

## Contents
- [1. Overview](#1-overview)
- [2. Script map](#2-script-map)
- [3. Fresh-machine setup](#3-fresh-machine-setup)
- [4. Data, checkpoints, and required files](#4-data-checkpoints-and-required-files)
- [5. Canonical rerun workflow](#5-canonical-rerun-workflow)
- [6. Optional training, validation, and test inference](#6-optional-training-validation-and-test-inference)
- [7. Command cookbook](#7-command-cookbook)
- [8. Common pitfalls](#8-common-pitfalls)
- [9. Links](#9-links)
- [10. License](#10-license)

---

## 1. Overview

### 1.1 One-line summary
CTransformer builds 4D embryonic cell morphology maps from membrane channels and supports downstream lineage tracing and molecular quantification.

### 1.2 Main pipeline

```mermaid
flowchart LR
    A[RawMemb 4D stacks] --> B[TUNETr / iTUNETr / sTUNETr / 4dTUNETr]
    B --> C[SegMemb]
    C --> D[SegCell instance]
    D --> E[Cell identity reassignment]
    E --> F[Morphology + contact quantification]
    F --> G[GUI-ready data for ITK-SNAP-CVE]
    D -. optional .-> H[integrated m2nGAN]
    H -. pseudo nuclei .-> I[Lineage tracing tools]
```

### 1.3 Core capabilities
- Multiple backbones are exported through `networks/__init__.py`; common names include `UNet`, `VNet`, `DMFNet`, `UNETR`, `SwinUNETR`, `ParallelSwinUNETR`, `OriginalSwinUNETR`, `ViT`, `MDFNetBin`, `TopoConstraintDMFNet`, and `TopoDMFNet`.
- Training modes: supervised, 4D, topology-constrained, semi-supervised
- Evaluation: membrane metrics plus cell-instance metrics such as Dice, Jaccard, and HD95
- Downstream analysis: volume, surface area, cell-cell contact area, and aggregated morphology statistics
- GUI export: cell-wise and fate-wise data for ITK-SNAP-CVE

### 1.4 Where the key files live
- `1_*.py ~ 8_*.py`: main workflow entry points
- `para_config/`: YAML configs for training, validation, inference, and post-processing
- `data_utils/`: dataset definitions, transforms, and sampling helpers
- `segmentation_utils/`: prediction and membrane-to-cell post-processing
- `train_utils/`: losses, validation, and topology utilities
- `lineage_gui_utils/`: lineage tree helpers and GUI data generation
- `m2ngan/`: integrated membrane-to-pseudo-nucleus model, workflows, and AceTree tools
- `run_commands.txt`: longer command cookbook with variants and shell notes
- `preprocess_script.py`, `calculate_quantitively.py`, and `put_apoptotic_cells.py`: supporting utilities and legacy helpers

---

## 2. Script map

| Stage | Script | Purpose | Typical input / output |
|---|---|---|---|
| 1 | `1_train_segmentation.py` | 3D supervised training | training data → `./ckpts/<net>/` |
| 1-4D | `1_4D_train_segmentation.py` | 4D context training | 4D dataset → `./ckpts/<net>/` |
| 2.5 | `2_5_validate_segmentation.py` | training-time validation | validation data + checkpoint dir → metrics and `./OutputData/...` |
| 3 | `3_test_segmentation.py` | test-set inference | test layout → `./OutputData/<net>_testing` |
| 3 | `3_run_segmentation.py` | running-set inference + optional cell segmentation | running dataset → `SegMemb` / `SegCell` under `output_data_path` |
| 4 | `4_train_topologically.py` | topology-constrained training | training data + topology loss → `./ckpts/<net>/` |
| 4 | `4_train_enhancement.py` | enhanced topology training | training data + enhancement path → `./ckpts/<net>/` |
| 4 | `4_train_enhancement_trying_mp.py` | multiprocessing variant | experimental training path |
| 4 | `4_semi_train_segmentation.py` | semi-supervised training | pseudo / synthesized data → `./ckpts/<net>/` |
| 5 | `5_validate_semi_supervised_topologically.py` | semi-supervised / topology validation | checkpoint + validation data → threshold sweep results |
| 6 | `6_build_cell_shape_map.py` | cell identity reassignment | `SegCell` + annotations → cell map output |
| 7 | `7_cell_morphological_analysis.py` | morphology and contact statistics | identity-assigned cells → `Statistics/` |
| 8 | `8_generate_gui_data.py` | GUI data generation | raw data + cell map + fate table → GUI folders |

Notes:
- `6/7/8` also have `for_app` variants for the `CellAppData` layout.
- `run_segmentation.py` is kept for compatibility and reference.
- If a script fails at `getattr(networks, net)` or `getattr(datasets, dataset_name)`, check the names in `networks/__init__.py` and `data_utils/datasets.py`.

---

## 3. Fresh-machine setup

### 3.1 Environment

```bash
conda env create -f environment.yml
conda activate CellUNetr
```

Recommended:
- Linux + CUDA GPU
- Python 3.9 (the environment file is pinned around this version)

Important:
- `environment.yml` contains a machine-specific `prefix` line from the original export. Treat the file as a template for your machine; if `conda env create` complains, remove or ignore that prefix in a local copy.
- The project depends on PyTorch, MONAI, and several topology / bioimage packages already listed in `environment.yml`.

### 3.2 Before you run anything
For article reruns, make sure the local paths in the chosen YAML point to your machine:
- `trained_model` or `validating_restore_model`
- `validating_restore_path` when a config scans a directory of checkpoints
- `run_data_path`
- `output_data_path`
- `running_embryo_names`
- `train_data_dir` / `valid_data_dir` if you retrain or validate
- `name_dictionary_path`, `cell_fate_dictionary`, and annotation roots for scripts `6/7/8`

---

## 4. Data, checkpoints, and required files

### 4.1 Data package
The published data package is linked here:

- Figshare DOI: <https://doi.org/10.6084/m9.figshare.27085657>

The repository itself does not store the large data package or checkpoints. Either place the files at the paths referenced by the configs, or edit the configs to match your local layout.

### 4.2 Training / validation layout
The standard training and evaluation loaders expect the following layout:

```text
DataSource/
└─ TrainingandEvaluation/
   ├─ training/
   │  ├─ RawMemb/
   │  ├─ RawNuc/
   │  └─ SegMemb/
   └─ evaluation/
      ├─ RawMemb/
      ├─ RawNuc/
      ├─ SegMemb/
      ├─ SegNuc/
      └─ SegCell/
```

Notes:
- `NiigzTrainDataset` reads the training root.
- `NiigzValidateDataset` reads the evaluation root and expects ground-truth `SegCell` when cell-instance metrics are enabled.
- The default configs use nucleus input, so `RawNuc` should be present for the standard 3D training and validation path.

### 4.3 Running / article-rerun layout
The canonical running path uses a per-embryo input root and a separate output root:

```text
DataSource/
└─ RunningDataset/
   └─ <embryo>/
      ├─ RawMemb/
      │  └─ <embryo>_<tp>_rawMemb.nii.gz
      └─ RawNuc/
         └─ <embryo>_<tp>_rawNuc.nii.gz
```

Outputs are written to the path configured in `output_data_path`:

```text
<output_data_path>/
└─ <embryo>/
   ├─ SegMemb/
   │  └─ <embryo>_<tp>_segMemb.nii.gz
   └─ SegCell/
      └─ <embryo>_<tp>_segCell.nii.gz
```

Important:
- For the current 3D running loader, keep both `RawMemb` and `RawNuc` available. The dataset class loads both channels for the standard running path.
- Some advanced 4D / SR configs use a different dataset class and different local roots; see `run_commands.txt` if you need those variants.

### 4.4 Checkpoint / restore table

| Config | What it is used for | Expected local checkpoint / restore |
|---|---|---|
| `para_config/3_TUNETr_running_iTUNETr.yaml` | main article rerun: membrane prediction plus cell segmentation | `./ckpts/iTUNETr_1_20231128/model_topoloss_6000_best_iTUNETr.pth` |
| `para_config/3_TUNETr_running_sTUNETr.yaml` | cell-only rerun on existing `SegMemb` outputs | `./ckpts/sTUNETr_1_20240203/model_epoch_1000_edt6_sTUNETr.pth` |
| `para_config/3_TUNETr_running_4dTUNETr.yaml` | advanced 4D / SR variant | a local `trained_model` path must be set in the YAML |
| `para_config/3_TUNETr_test.yaml` | holdout / test-set inference | `./ckpts/TUNETr_20231009/model_epoch_5150_topoloss_best.pth` |
| `para_config/2_TUNETr_VALIDATE.yaml` | checkpoint directory sweep for validation | `./ckpts/sTUNETr_1_20240203/` |
| `para_config/5_Semi_Supervised_Topologically_Validate.yaml` | semi-supervised / topology validation | `./ckpts/SwinUNETR_1_20230904/model_epoch_5000_best.pth` |

If you train from scratch, the training scripts write checkpoints to `./ckpts/<net>/` and save both `model_epoch_*.pth` and `model_last.pth`.

### 4.5 Required lineage / annotation files for downstream steps
The downstream post-processing scripts need these kinds of files:
- `name_dictionary_TUNETr.csv` or a compatible `name_dictionary.csv`
- `CellFate.xls`
- `CD<embryo>.csv`
- `AnnotatedNuc/<embryo>_<tp>_annotatedNuc.nii.gz`
- For app-format workflows, the `CellAppData` layout used by the `_for_app` scripts

---

## 5. Canonical rerun workflow

### 5.1 Before you press Enter
For the standard article rerun, the checklist is:

- [ ] `conda activate CellUNetr` works on your machine
- [ ] the chosen running YAML points at your local `trained_model`, `run_data_path`, and `output_data_path`
- [ ] `running_embryo_names` matches the embryos you actually want to process
- [ ] `RawMemb` and `RawNuc` exist for each embryo under `run_data_path`
- [ ] the checkpoint referenced by `trained_model` exists
- [ ] `is_predict_memb` and `is_segment_cell` are set the way you want
- [ ] `is_input_nuc_channel` matches the config and data you prepared
- [ ] the `output_data_path` directory is writable

### 5.2 Main rerun command
For the common article rerun path, use the running config that predicts membrane and then generates cell instances:

```bash
python 3_run_segmentation.py -cfg para_config/3_TUNETr_running_iTUNETr.yaml -gpu 0
```

What this does:
- loads the checkpoint in `trained_model`
- reads `run_data_path/<embryo>/RawMemb` and `RawNuc`
- writes membrane results to `<output_data_path>/<embryo>/SegMemb`
- if `is_segment_cell: True`, converts membrane predictions to cell instances and writes `<output_data_path>/<embryo>/SegCell`

Notes:
- If a running config sets `is_predict_memb: False`, it assumes `SegMemb` already exists under `output_data_path` and only performs the cell-instance post-processing step.
- If you use a 4D / SR config, check the YAML carefully before running it on a new machine.

### 5.3 Downstream identity mapping and quantification
After `SegCell` is ready, run the downstream steps with explicit paths:

```bash
python 6_build_cell_shape_map.py \
  --embryo_names 170704plc1p1,200113plc1p2 \
  --segmented_root_path <ABS_PATH_TO_OUTPUT_DATA_ROOT> \
  --annotated_root_path <ABS_PATH_TO_ANNOTATED_ROOT> \
  --name_dictionary_path <ABS_PATH_TO_name_dictionary_TUNETr.csv> \
  --cell_fate_dictionary <ABS_PATH_TO_CellFate.xls> \
  --output_saving_path <ABS_PATH_TO_CELLULAR_MAP_OUTPUT>
```

```bash
python 7_cell_morphological_analysis.py \
  --embryo_names 170704plc1p1 \
  --cell_identity_assigned_path <ABS_PATH_TO_CELLULAR_MAP_OUTPUT> \
  --annotated_root_path <ABS_PATH_TO_ANNOTATED_ROOT> \
  --name_dictionary_path <ABS_PATH_TO_name_dictionary_TUNETr.csv>
```

```bash
python 8_generate_gui_data.py \
  --is_generate_cell_wise_gui_data true \
  --is_generate_fate_wise_gui_data true \
  --embryo_names 200113plc1p2 \
  --cell_identity_assigned_path <ABS_PATH_TO_CELLULAR_MAP_OUTPUT> \
  --raw_3d_data_root <ABS_PATH_TO_RAW_DATA_ROOT> \
  --name_dictionary_path <ABS_PATH_TO_name_dictionary_TUNETr.csv> \
  --save_cell_wise_gui_folder <ABS_PATH_TO_SAVE_CELL_WISE_GUI> \
  --cell_fate_dictionary <ABS_PATH_TO_CellFate.xls> \
  --to_save_fate_wise_gui_folder <ABS_PATH_TO_SAVE_FATE_WISE_GUI>
```

Expected outputs:
- cell-map files under `<ABS_PATH_TO_CELLULAR_MAP_OUTPUT>/<embryo>/`
- intermediate CSVs under `<ABS_PATH_TO_CELLULAR_MAP_OUTPUT>/middle_materials/<embryo>/`
- statistics under `<ABS_PATH_TO_CELLULAR_MAP_OUTPUT>/Statistics/<embryo>/`
- GUI-ready folders under the paths passed to script 8

If you use the `CellAppData` layout, switch to the `_for_app` variants listed in `run_commands.txt`.

---

## 6. Optional training, validation, and test inference

Use this section if you need to retrain or compare models. The article rerun usually does not require starting from scratch.

### 6.1 Training examples

```bash
python 1_train_segmentation.py \
  -cfg para_config/1_3DUNet_TRAIN.yaml \
  -gpu 0 \
  --logging_suffix train_3dunet
```

```bash
python 4_train_topologically.py \
  -cfg para_config/1_1_TUNETr_Topologically_TRAIN.yaml \
  -gpu 0 \
  --logging_suffix topo_train
```

```bash
python 4_semi_train_segmentation.py \
  -cfg para_config/4_TUNETr_Semisupervised_TRAIN_sTUNETr.yaml \
  -gpu 0 \
  --logging_suffix semi_train
```

### 6.2 Validation examples

```bash
python 2_5_validate_segmentation.py \
  -cfg para_config/2_TUNETr_VALIDATE.yaml \
  -gpu 0 \
  --logging_suffix validate_tunetr
```

```bash
python 5_validate_semi_supervised_topologically.py \
  -cfg para_config/5_Semi_Supervised_Topologically_Validate.yaml \
  -gpu 0 \
  --logging_suffix topo_validate
```

### 6.3 Holdout / test inference

```bash
python 3_test_segmentation.py \
  -cfg para_config/3_TUNETr_test.yaml \
  -gpu 0
```

This path uses `test_data_path` in the YAML and writes to `./OutputData/<net>_testing`.

---

## 7. Command cookbook

`run_commands.txt` contains the longer command cookbook: 4D / SR variants, app-format post-processing, Linux shell line continuations, and an optional `compileall` smoke check.

Use it as the extended reference for command variants, but keep this README as the canonical fresh-machine guide.

The former standalone m2nGAN repository is now integrated. Generate a complete
CellAtlas running dataset from membrane-only input with:

```bash
python -m cellatlas_workflow.cli run-m2ngan rawmemb \
  --input-root <RAW_DATASET_ROOT> \
  --output-root <CANONICAL_DATASET_ROOT> \
  --device cuda:2
```

Use `run-m2ngan segcell --help` for the SegCell-to-pseudo-nucleus workflow.

---

## 8. Common pitfalls

- `environment.yml` is an exported environment file and still contains the original machine-specific `prefix` line.
- Many older YAMLs still point at `/home/cimda/...` or other local paths; update them before rerunning.
- The 3D running loader expects both `RawMemb` and `RawNuc` to be present for the standard path.
- `dataset_name` must match a class in `data_utils/datasets.py`.
- `net` must match an exported name in `networks/__init__.py`.
- `-gpu` is usually passed as `-gpu 0`, but `-gpu 0,1` and `-gpu [0,1]` are also supported by the parser.
- Scripts `6/7/8` ship with hard-coded sample defaults; always pass explicit paths when you actually run them.
- The `CellAppData` workflow is separate from the standard `DataSource` layout.
- If you see an empty `SegCell` or `Statistics` folder, check `trained_model`, `output_data_path`, `running_embryo_names`, and `is_segment_cell` first.

---

## 9. Links

- CTransformer data and software package (Figshare DOI)  
  <https://doi.org/10.6084/m9.figshare.27085657>

- Integrated m2nGAN documentation: `m2ngan/README.md`
- Original m2nGAN upstream: <https://github.com/chiellini/m2nGAN>

- CMap repository (manual layout reference)  
  <https://github.com/chiellini/CMap>

---

## 10. License

MIT License. See `LICENSE`.
