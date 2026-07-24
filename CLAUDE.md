# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

CTransformer / CellAtlas: deep-transformer-based 3D/4D cell membrane segmentation (TUNETr family) and downstream cell morphology quantification for embryonic imaging. Stack is PyTorch + MONAI. The former standalone membrane→pseudo-nucleus package is integrated under `m2ngan/`.

Canonical human docs: `README.md` (fresh-machine + article rerun), `run_commands.txt` (command cookbook), `AGENTS.md` (repo guidelines), `docs/` (merge notes and revision benchmarks). Prefer those for full recipes; keep this file as the agent map.

## Environment and common commands

```bash
conda activate CellUNetr   # Python 3.9 / PyTorch / MONAI from environment.yml
```

Create env (if needed): `conda env create -f environment.yml`. The file is an export and may contain a machine-specific `prefix`; remove it locally if conda rejects it.

Work from the CellAtlas repository root. Prefer physical GPUs **2** and **3** on this host (check `nvidia-smi` first). Single-GPU default: `-gpu 2` or `--device cuda:2`. Two-GPU: `CUDA_VISIBLE_DEVICES=2,3`. Do not use GPU 0/1 unless explicitly requested; do not kill or oversubscribe other users' jobs.

### Smoke checks and tests

```bash
# Syntax smoke test after edits
python -m compileall -f 1_train_segmentation.py 3_run_segmentation.py 8_generate_gui_data.py m2ngan cellatlas_workflow

# Only formal unit suite today (CPU-only m2nGAN integration)
python -m unittest discover -s tests -p 'test_m2ngan_integration.py'

# Single test class / method
python -m unittest tests.test_m2ngan_integration.SlidingWindowTests
python -m unittest tests.test_m2ngan_integration.WorkflowPathTests.test_segcell_paths_follow_cellatlas_naming
```

There is no project-wide pytest/lint/coverage setup. Other `test_*.py` files at the repo root are local data checks and may need path edits. For image pipeline changes: run `compileall`, the m2nGAN tests if `m2ngan/` or its CLI wrapper changed, and the smallest relevant workflow command on a tiny embryo/timepoint subset. Verify shape, dtype, affine/spacing, slice/page order, and visual alignment.

### Numbered workflow entry points

| Stage | Script | Role |
|---|---|---|
| 1 | `1_train_segmentation.py` | supervised 3D training |
| 1-4D | `1_4D_train_segmentation.py` | 4D context training |
| 2.5 | `2_5_validate_segmentation.py` | training-time validation |
| 3 | `3_run_segmentation.py` | running-set inference (membrane + optional cell instances) |
| 3 | `3_test_segmentation.py` | holdout/test-set inference |
| 3 | `3_adaptive_segmentation.py` | multi-source SegMemb scoring/selection + membrane2cell |
| 4 | `4_train_topologically.py` | topology-constrained training |
| 4 | `4_semi_train_segmentation.py` | semi-supervised training |
| 5 | `5_validate_semi_supervised_topologically.py` | semi/topology validation |
| 6 | `6_build_cell_shape_map.py` | cell identity reassignment |
| 7 | `7_cell_morphological_analysis.py` | morphology / contact statistics |
| 8 | `8_generate_gui_data.py` | ITK-SNAP-CVE GUI export |

Scripts 6/7/8 also have `_for_app` variants for the `CellAppData` layout. Optional Cellpose3D adaptive backup: `run_cellpose3d_adaptive.py` (vendored method under `adaptive_methods/cellpose3d/`).

Training / inference CLI pattern:

```bash
python <script>.py -cfg para_config/<config>.yaml -gpu 2 [--logging_suffix tag]
```

Downstream scripts 6/7/8 use argparse with explicit `--path`-style arguments (they ship hard-coded sample defaults — always pass real paths). Full cookbook: `run_commands.txt`.

Canonical article-style running command:

```bash
python 3_run_segmentation.py -cfg para_config/3_TUNETr_running_iTUNETr.yaml -gpu 2
```

Adaptive multi-source (score existing SegMemb only):

```bash
python 3_adaptive_segmentation.py -cfg para_config/3_DMFNet_TUNETr_adaptive_new6.yaml -gpu 2 --mix_only
```

### Integrated m2nGAN and workflow CLI

Run from CellAtlas root in `CellUNetr`. Do **not** install `m2ngan/requirements.txt` over this env (that pin is the old Python 3.7 standalone stack).

```bash
# Membrane-only volumes → canonical RawMemb + RawNuc running dataset
python -m cellatlas_workflow.cli run-m2ngan rawmemb \
  --input-root <MEMBRANE_ONLY_ROOT> \
  --output-root <CANONICAL_RUNNING_ROOT> \
  --device cuda:2

# Existing SegCell → pseudo-nucleus RawNuc under the segmentation output tree
python -m cellatlas_workflow.cli run-m2ngan segcell \
  --source-root <SEGMENTATION_OUTPUT_ROOT> \
  --device cuda:2

# AceTree / CD interoperability
python -m m2ngan.tools.export_acetree_tifs --help
python -m m2ngan.tools.rewrap_acetree_tifs --help
python -m m2ngan.tools.cd_to_segnuc --help

# Other cellatlas_workflow helpers
python -m cellatlas_workflow.cli scan-manifest --help
python -m cellatlas_workflow.cli run-segmentation --help
python -m cellatlas_workflow.cli quantify --help
python -m cellatlas_workflow.cli benchmark-segmentation --help
```

Default m2nGAN checkpoint (gitignored): `ckpts/m2nCGAN/experiment_name/latest_net_G_A_pre.pth`. AceTree TIFF export requires exactly `tifffile==2021.11.2` (enforced by env and runtime guard). Migration table and policy: `docs/m2ngan_repository_merge.md`. Package docs: `m2ngan/README.md`, `m2ngan/AGENTS.md`.

There is **no** nested `m2nCGAN/` tree in this repo; `m2ngan/` is the single source.

## Architecture

### Pipeline flow

```
RawMemb (+ RawNuc) → TUNETr / adaptive SegMemb → watershed SegCell
  → identity map (6) → morphology/contact stats (7) → GUI data (8)
Optional: RawMemb or SegCell → m2nGAN → pseudo RawNuc → AceTree / lineage tools
```

### Source modules (big picture)

| Area | Role |
|---|---|
| `networks/` | Backbones exported in `networks/__init__.py`: `DMFNet`, `MDFNetBin`, `EDTDMFNet`, `TopoConstraintDMFNet`, `TopoDMFNet`, `VNet`, `UKAN3D`, `SwinUNETR`, `ParallelSwinUNETR`, `OriginalSwinUNETR`, `UNet`, `UNETR`, `ViT`. YAML `net` must match an export name. |
| `data_utils/` | Datasets (`NiigzTrainDataset`, `NiigzValidateDataset`, `NiigzTestDataset`, `NiigzRunDataset`, `Niigz4DTrainDataset`, `Niigz4DRunDataset`, `NiigzSynthesizedTrainDataset`, `NiigzMembraneEnhancementDataset`, `MemNucEdtTrainDataset`), transforms, EDT augmentations, sampling. YAML `dataset_name` must match a class in `datasets.py`. |
| `train_utils/` | Losses (`criterions.py`), per-epoch validation, topology loss helpers, multiproc train helpers. |
| `segmentation_utils/` | Sliding-window prediction (`prediction.py`), membrane→cell watershed (`instance_segmentation.py`, `ProcessLib.py`), adaptive multi-source scoring/mixing (`adaptive_quality.py`, `adaptive_mixing.py`). |
| `utils/` | Shared NIfTI I/O (`nib_load` / `nib_save` in `data_io.py`) and image helpers. Prefer these for new NIfTI code. |
| `lineage_gui_utils/` | Lineage tree + GUI export helpers used by script 8. |
| `cellatlas_workflow/` | Reusable CLI wrappers: dataset adapters (NIfTI/OME-TIFF/PlantSeg/Zarr/ascidian), manifests, quantification, benchmarks, and `run-m2ngan` (delegates to `m2ngan`). |
| `m2ngan/` | Integrated CycleGAN package: `inference.py` (`M2NGANPredictor`), `workflows.py` (rawmemb/segcell dataset workflows), `cli.py`, `models/`, `options/`, `utils/` + case-sensitive legacy `Utils/`, `tools/` (AceTree/CD), historical analysis scripts. New code should call `M2NGANPredictor` / workflow APIs, not hard-code old paths. |
| `para_config/` | YAML configs + `parser.py` (`AttrDict` YAML loader used by numbered scripts). |
| `adaptive_methods/` | Vendored third-party methods used as adaptive backups (Cellpose3D). |
| `baseline_configs/`, `docs/`, `revision_scripts/` | Revision/benchmark support material. |

Numbered top-level scripts are thin orchestration entry points: parse YAML via `para_config.parser`, `getattr(networks, net)`, `getattr(datasets, dataset_name)`, then call train/predict/postprocess helpers. If `getattr` fails, the name is wrong or missing from `__init__.py` / `datasets.py`.

### Config system

All train/val/infer configs are YAML under `para_config/`. Important fields:

- `net` — model export name
- `dataset_name` — dataset class name
- `trained_model` / `validating_restore_model` / `validating_restore_path` — checkpoint file or directory
- `train_data_dir`, `valid_data_dir`, `run_data_path`, `output_data_path`, `test_data_path`
- `running_embryo_names` — subset of embryos for running inference
- `is_predict_memb`, `is_segment_cell`, `is_input_nuc_channel` — behavior flags
- GPU CLI: `-gpu 2`, `-gpu 2,3`, or `-gpu [2,3]`

Many YAMLs still contain absolute paths from other machines (`/home/cimda/...`). Update paths before long runs. Prefer editing YAML paths over hard-coding new absolutes in Python.

### Data layout conventions

Training / evaluation:

```text
DataSource/TrainingandEvaluation/
  training/{RawMemb, RawNuc, SegMemb}/
  evaluation/{RawMemb, RawNuc, SegMemb, SegNuc, SegCell}/
```

Running / article rerun (per embryo):

```text
DataSource/RunningDataset/<embryo>/{RawMemb, RawNuc}/
  <embryo>_<tp>_rawMemb.nii.gz
  <embryo>_<tp>_rawNuc.nii.gz
```

Outputs:

```text
<output_data_path>/<embryo>/{SegMemb, SegCell}/
  <embryo>_<tp>_segMemb.nii.gz
  <embryo>_<tp>_segCell.nii.gz
```

Standard 3D running loaders expect both `RawMemb` and `RawNuc`. m2nGAN `rawmemb` workflow can synthesize the missing RawNuc side into a canonical running tree. App-format (`CellAppData`) is a separate layout used only by `_for_app` scripts.

Downstream identity/GUI steps also need lineage/annotation assets such as `name_dictionary_TUNETr.csv`, `CellFate.xls`, `CD<embryo>.csv`, and `AnnotatedNuc/`.

### Model I/O conventions

- Volume tensor shape: `[Batch, Channel, Depth, Height, Width]` (NIfTI axes transposed XYZ → ZXY in loaders).
- Membrane models typically regress a single-channel EDT/distance map at patch resolution; predictions are resized to full volume, scaled by 256, saved as `.nii.gz`.
- Membrane ground truth uses EDT via `contour_distance()` in `data_utils/augmentations.py`.
- Membrane → cell instances uses watershed post-processing (multiprocessing batch helpers).
- SR (super-resolution) variants may use z-downsample factor 4 when saving membrane predictions — check the specific YAML/dataset.
- m2nGAN preserves axis order, interpolation, affine/spacing, dtypes, and names like `<embryo>_<time>_rawNuc.nii.gz`; AceTree TIFF page ordering is part of the contract.

### Checkpoints and large artifacts

- Training writes under `./ckpts/<net>/` (`model_epoch_*.pth`, `model_last.pth`, topology-best names for some runs).
- Main article running checkpoint example: `./ckpts/iTUNETr_1_20231128/model_topoloss_6000_best_iTUNETr.pth` (see README checkpoint table).
- Gitignored / do not commit: `DataSource/`, `OutputData/`, `ckpts/`, `logs/`, `*.pth` / `*.pt` / `*.ckpt`, large zips, generated NIfTI/TIFF.

## Coding conventions

- Python, 4-space indent; `snake_case` functions/modules, `PascalCase` classes.
- Preserve numbered workflow script names and YAML prefixes (`1_*_TRAIN.yaml`, `3_*_running.yaml`, …).
- Keep machine-specific paths in YAML or CLI args, not new hard-coded absolute paths in library code.
- Route NIfTI through `utils.data_io` where possible; in m2nGAN package code use `m2ngan.utils` (retain case-sensitive `Utils/` only for legacy script imports).
- Prefer focused commits; do not stage datasets, checkpoints, logs, or generated outputs unless explicitly requested. Prefer explicit `git add <paths>` over `git add .`.

## Where to look next

- Fresh-machine + paper rerun: `README.md` (and `README_zh.md`)
- Extended command variants: `run_commands.txt`
- Agent/repo guidelines (GPU, testing, PR notes): `AGENTS.md`
- m2nGAN merge / command migration: `docs/m2ngan_repository_merge.md`, `m2ngan/README.md`, `m2ngan/AGENTS.md`
- Cross-dataset / revision notes: `docs/`, `revision_status.md`, `revision_command_log.md`
- Data package: Figshare DOI in README (`https://doi.org/10.6084/m9.figshare.27085657`)
