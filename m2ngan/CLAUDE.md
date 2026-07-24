# CLAUDE.md

> This file is retained from the former standalone m2nCGAN repository for historical context.
> **Canonical CellAtlas guidance:** repository-root `CLAUDE.md`, `m2ngan/AGENTS.md`, and `docs/m2ngan_repository_merge.md`.
> Preferred commands start from `/home/zelinli6/CellAtlas` with `python -m cellatlas_workflow.cli run-m2ngan` and `python -m m2ngan.tools.*`.

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project purpose (current state)
This repository implements a 3D CycleGAN-style model for translating membrane fluorescence volumes to pseudo nuclei volumes, and a collection of dataset/analysis utilities for generating nuclei GT, resampling/registration, and lineage-expression analysis.

## Important repo notes
- There is **no existing CLAUDE.md** in this repo; this file is the initial guidance.
- There is a `README.md`, but it only contains a short project summary.
- No `.cursor/rules`, `.cursorrules`, or `/.github/copilot-instructions.md` were found.
- There is no test framework or lint/formatter configuration wired in (no Makefile, no `pytest` config, no `ruff`/`flake8` config, no `tox`).

## High-level architecture

### 1) Core training/inference flow
- `train.py` is the training entrypoint:
  - Parses options via `TrainOptions` (`options/train_options.py`)
  - Builds transforms from `utils/NiftiDataset.py`
  - Loads samples with `NifitDataSet`
  - Creates a model with `models.create_model()` and runs epoch/step loops
- `test.py` is the inference script:
  - Parses `TestOptions` (`options/test_options.py`)
  - Uses the same dataset/transform utilities for preprocessing
  - Runs sliding-window inference and writes SimpleITK results.

### 2) Model abstraction and concrete implementations
- `models/base_model.py`: shared lifecycle API (`setup`, `optimize_parameters`, `get_current_losses`, schedulers, checkpoints).
- `models/__init__.py`: model factory; resolves class by `--model` and injects model-specific CLI defaults.
- `models/cycle_gan_model.py`: main training model (`CycleGANModel`) with generators/discriminators + GAN + cycle + identity losses.
- `models/test_model.py`: lightweight test-only model wrapper around a generator.
- `models/networks3D.py`: network constructors for Generator/Discriminator + losses + normalization + learning-rate schedulers.

### 3) Dataset and transforms
- `utils/NiftiDataset.py`: dataset classes and most domain-specific transforms:
  - `NifitDataSet`, `NifitDataSet_testing`
  - `Resample`, `Padding`, `RandomCrop`, `Augmentation`, `Registration`, etc.
- `utils/utils.py`, `utils/data_io.py`, and `Utils/data_io.py`/`Utils/data_structure.py`: file/IO and cell lineage parsing helpers.
- `utils/visualizer.py`: simple training log writer (`loss_log.txt`) and stdout summary.

### 4) Supporting scripts (non-core)
- Data prep for training:
  - `process_for_m2nGAN.py`, `generate_plot_pseudo_nuc.py`, `check_loader_patches.py`
- Prediction/format post-processing:
  - `3dniigz_to_2dtif.py`, `Utils/niigz3d_to_tiff2d.py`, `resize_m2nGAN_results.py`, `tem.py`
- Lineage/tree analytics:
  - `lineage_stat/data_structure.py`, `generate_lineage_tree_files.py`, `plot_lineage_tree_and_reproducibility.py`, `plot_quantitative_fitures.py`
- Misc utilities: `Utils/dataset.py`, `Utils/nuc_preprocess.py`, `Utils/preprocess_lib.py`, `calculate_cellular_expression.py`.

## Common development commands

> All commands assume repository root = `/home/zelinli6/m2nCGAN` unless noted.

### Environment setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Quick syntax sanity check
```bash
python -m compileall train.py test.py models/*.py utils/*.py options/*.py lineage_stat/*.py
```

### Data inspection / one-batch smoke check
```bash
python check_loader_patches.py --data_path /path/to/train --resample --batch_size 1 --patch_size 128 128 64
```

This opens interactive matplotlib slice-viewers (if display is available) and is the quickest practical smoke check for dataset/transform plumbing.

### Training
```bash
# See available CLI defaults
python train.py --help

# Start a short warmup run (adjust options for your setup)
python train.py \
  --name quick_debug \
  --batch_size 2 \
  --patch_size 128 128 64 \
  --niter 1 --niter_decay 1 \
  --gpu_ids 0
```

Notes:
- `train.py` currently overwrites `opt.data_path` with a hardcoded absolute path near the top-level script body.
- `opt.checkpoints_dir` defaults to `./checkpoints`; model artifacts are saved there.

### Inference
```bash
python test.py --help
python test.py
```

Notes:
- `test.py` currently uses hardcoded `images_path` and `output_path` values near script bottom.

### Single-case style validation (no test framework present)
Since there is no `pytest`/unit-test suite in-repo, the practical “single test” equivalents are:
- run one focused script on a tiny subset:
  ```bash
  python test.py --which_epoch latest
  ```
- run one preprocessing function directly:
  ```bash
  python - <<'PY'
  from utils.NiftiDataset import NifitDataSet
  print('NifitDataSet import ok')
  PY
  ```

### Checkpoint / output artifacts
- Training logs are written to `checkpoints/<experiment_name>/loss_log.txt`.
- Visual/sample outputs are also under checkpoints via the model pipeline.

## Developer caveats
- Several scripts contain absolute filesystem paths (often `/home/cimda/...`), so adapt path arguments or edit scripts before running on another machine.
- Several utility scripts are experimental/analysis-focused and rely on local dataset conventions; they are not wired into one unified CLI.
