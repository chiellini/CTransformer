# Repository Guidelines

## Project Structure & Module Organization

`m2ngan/` is the only m2nGAN source tree in CellAtlas.

| Path | Role |
|---|---|
| `cli.py`, `inference.py`, `workflows.py` | Integrated workflow used by `cellatlas_workflow` |
| `tools/` | **Canonical** conversion / AceTree / CD commands |
| `models/`, `options/` | CycleGAN model and CLI options |
| `utils/` | **Canonical** NIfTI datasets, transforms, I/O helpers |
| `Utils/` | Case-sensitive **shims + historical helpers** for old scripts |
| top-level `export_acetree_tifs.py`, `rewrap_acetree_tifs.py`, `cd_to_segnuc.py` | Thin wrappers → `tools/` |
| other top-level `*.py` | Historical dataset-specific scripts (often hard-coded paths) |

Keep generated datasets, predictions, and checkpoints out of version control.

## Preferred commands

```bash
# From CellAtlas root
python -m unittest discover -s tests -p 'test_m2ngan_integration.py'
python -m cellatlas_workflow.cli run-m2ngan rawmemb --help
python -m cellatlas_workflow.cli run-m2ngan segcell --help
python -m m2ngan.tools.export_acetree_tifs --help
python -m compileall -q m2ngan
```

Do not install `requirements.txt` over the active CellAtlas environment.

## Coding Style & Naming Conventions

Use four-space indentation, `snake_case` for modules/functions/variables, and
`PascalCase` for classes. Follow nearby code (no formatter/linter is configured).
Preserve NIfTI axis order, interpolation, dtypes, names such as
`<embryo>_<time>_rawNuc.nii.gz`, and TIFF page ordering.

When fixing AceTree / I/O behaviour, edit `tools/` or `utils/` — not the
top-level shims and not duplicated historical copies.

## Testing Guidelines

Focused tests: `../tests/test_m2ngan_integration.py`. `test.py` is legacy
inference, not a unit suite. After image-path changes, verify shape, dtype,
affine/spacing, slice direction, page count, and visual alignment.

## Commit & Pull Request Guidelines

History favors short summaries such as `Improve TIFF conversion workflow`.
Use concise imperative subjects and keep each commit single-purpose. PRs should
state the workflow stage changed, commands run, environment/GPU, test dataset
and timepoints, and output paths. Include before/after images for visual
changes.

## GPU and Data Safety

Check `nvidia-smi` before GPU work. Prefer physical GPU 2 (or 3 if busy);
`CUDA_VISIBLE_DEVICES=2,3` for two-GPU runs. Do not oversubscribe or interrupt
existing jobs. Do not commit checkpoints, raw biological data, generated
NIfTI/TIFF files, credentials, or personal absolute paths.
