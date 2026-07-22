# Repository Guidelines

## Project Structure & Module Organization
CTransformer is a Python pipeline for 3D/4D membrane segmentation, cell reconstruction, morphology quantification, and GUI export. Top-level numbered scripts (`1_*.py` through `8_*.py`) are the main workflow entry points. Core code is split across `networks/` for model backbones, `data_utils/` for datasets/transforms, `train_utils/` for losses and validation, `segmentation_utils/` for prediction/post-processing, `utils/` for shared I/O, and `lineage_gui_utils/` for GUI data. Reusable wrappers live in `cellatlas_workflow/`. The integrated membrane-to-pseudo-nucleus model and AceTree tools live in `m2ngan/`; its focused tests are in `tests/`. YAML configs are in `para_config/`, while supporting configs and documentation are in `baseline_configs/` and `docs/`. Large local artifacts belong in ignored paths such as `DataSource/`, `OutputData/`, `ckpts/`, and `logs/`.

## Build, Test, and Development Commands
- `conda env create -f environment.yml`: create the Python 3.9/CUDA environment. If conda rejects the exported `prefix`, remove it in a local copy.
- `conda activate CellUNetr`: activate the environment.
- `python -m compileall -f 1_train_segmentation.py 3_run_segmentation.py 8_generate_gui_data.py m2ngan cellatlas_workflow`: syntax smoke test for edited scripts and packages.
- `python 3_run_segmentation.py -cfg para_config/3_TUNETr_running_iTUNETr.yaml -gpu 2`: run standard inference.
- `python 1_train_segmentation.py -cfg para_config/1_3DUNet_TRAIN.yaml -gpu 2 --logging_suffix train_3dunet`: launch a baseline training run.
- `python -m unittest discover -s tests -p 'test_m2ngan_integration.py'`: run CPU-only m2nGAN integration tests.
- `python -m cellatlas_workflow.cli run-m2ngan rawmemb --help`: inspect the integrated RawMemb-to-RawNuc workflow.
See `run_commands.txt` for full training, validation, post-processing, and GUI examples.

Run integrated m2nGAN commands from the CellAtlas root in the `CellUNetr` environment. The former standalone repository's Python 3.7 setup and hard-coded path blocks do not apply to this maintained package.

## GPU Usage
When a task benefits from GPU acceleration, prefer physical GPUs 2 and 3. For a single-GPU job, check `nvidia-smi` first, then use GPU 2 by default and GPU 3 only if GPU 2 is unavailable or already busy. For two-GPU jobs, prefer `CUDA_VISIBLE_DEVICES=2,3`. Do not interrupt existing processes or oversubscribe GPU memory.

## Coding Style & Naming Conventions
Use Python with 4-space indentation. Prefer `snake_case` for functions, variables, and modules, and `PascalCase` for classes. Preserve numbered workflow names and YAML prefixes (`1_*_TRAIN.yaml`, `3_*_running.yaml`, etc.). Keep machine-specific paths in YAML or CLI arguments rather than hard-coding new local paths. Route NIfTI reads/writes through `utils/data_io.py` helpers where possible. In `m2ngan/`, preserve axis order, interpolation, affine/spacing, dtype, and names such as `<embryo>_<time>_rawNuc.nii.gz`; AceTree TIFF page ordering is also part of the data contract.

## Testing Guidelines
There is no formal coverage target or comprehensive pytest suite. Run the m2nGAN `unittest` module above when touching `m2ngan/` or its workflow wrapper; other `test_*.py` files may be local data checks requiring path edits. Also run `compileall` plus the smallest relevant workflow command with a tiny dataset. For image changes, verify shape, dtype, affine/spacing, slice direction, and visual alignment. Record the exact config, checkpoint, embryo/timepoint subset, and output directory.

## Commit & Pull Request Guidelines
Git history uses short, direct messages such as `update readme` and `Add CLAUDE.md...`; keep commits concise and imperative. Pull requests should describe the changed workflow stage, list configs touched, include commands run, and note required data/checkpoints. Add screenshots or figure paths when GUI or visualization outputs change. Do not commit large datasets, checkpoints, logs, or generated output unless explicitly requested.

## Security & Configuration Tips
Before sharing configs, scrub absolute personal paths and verify that `trained_model`, `run_data_path`, `output_data_path`, and annotation paths point to portable or documented locations. Keep external data, generated NIfTI/TIFF files, and m2nGAN outputs out of git. The default m2nGAN checkpoint belongs under `ckpts/m2nCGAN/`, not inside the package.
