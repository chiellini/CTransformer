# Repository Guidelines

## Project Structure & Module Organization

`train.py` and `test.py` are the primary training and inference entry points for the 3D CycleGAN-style m2nGAN pipeline. Model definitions live in `models/`, CLI configuration in `options/`, and NIfTI datasets and transforms in `utils/`. The case-sensitive `Utils/` directory contains older preprocessing and I/O helpers; preserve its imports and do not casually merge it with `utils/`. Lineage and expression utilities are in `lineage_stat/` and top-level scripts such as `calculate_cellular_expression.py`. Conversion tools include `3dniigz_to_2dtif.py` and `Utils/niigz3d_to_tiff2d.py`. Reference images are under `images/`; keep generated datasets, predictions, and checkpoints out of version control.

## Build, Test, and Development Commands

```bash
conda create -n m2ngan python=3.7
conda activate m2ngan
python -m pip install --upgrade "pip<24.1"
python -m pip install -r requirements.txt
python train.py --help
python test.py --help
python 3dniigz_to_2dtif.py
python -m compileall train.py test.py models utils Utils options lineage_stat
```

Use the pinned 64-bit Python 3.7 stack; update numerical and image packages only as a tested set. Training and inference scripts contain dataset-specific path blocks, so verify paths before running. TIFF conversion is required before ACEtree processing.

## Coding Style & Naming Conventions

Use four-space indentation, `snake_case` for modules, functions, and variables, and `PascalCase` for classes. Follow nearby code because no formatter or linter is configured. Keep edits focused and preserve NIfTI axis order, interpolation, dtypes, filename patterns such as `<embryo>_<time>_rawNuc.nii.gz`, and TIFF page ordering.

## Testing Guidelines

There is no automated test suite or coverage threshold; `test.py` performs inference rather than unit testing. Run `compileall`, then exercise the smallest representative volume or timepoint. For image changes, verify shape, dtype, affine or spacing, slice direction, page count, and visual alignment. Use `check_loader_patches.py` for interactive loader diagnostics when a display is available.

## Commit & Pull Request Guidelines

History favors short summaries such as `Improve TIFF conversion workflow`. Use concise imperative subjects and keep each commit single-purpose. Pull requests should state the workflow stage changed, commands run, environment and GPU used, test dataset and timepoints, and output paths. Include before-and-after images for visual or registration changes, and disclose compatibility or dependency changes.

## GPU and Data Safety

Check `nvidia-smi` before GPU work. Prefer physical GPU 2 for one job, GPU 3 if it is busy, and `CUDA_VISIBLE_DEVICES=2,3` for two-GPU runs. Do not oversubscribe memory or interrupt existing jobs. Do not commit checkpoints, raw biological data, generated NIfTI or TIFF files, credentials, or personal absolute paths.
