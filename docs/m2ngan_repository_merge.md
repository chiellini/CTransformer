# m2nGAN repository merge

`CellAtlas/m2ngan/` is the **single** source tree for m2nGAN. It holds:

1. **Maintained package APIs** used by CellAtlas workflows
2. **Canonical tools** under `m2ngan/tools/`
3. **Historical scripts** retained for experiment replay (often with hard-coded paths)

There is no nested `m2nCGAN/` directory and no empty `legacy/` mirror. Datasets,
checkpoints, IDE state, caches, and generated NIfTI/TIFF files stay outside Git.

## Canonical entry points (use these)

| Task | Command (from CellAtlas root) |
|---|---|
| RawMemb → RawNuc | `python -m cellatlas_workflow.cli run-m2ngan rawmemb ...` |
| SegCell → RawNuc | `python -m cellatlas_workflow.cli run-m2ngan segcell ...` |
| Train | `python -m m2ngan.train ...` |
| CD → SegNuc | `python -m m2ngan.tools.cd_to_segnuc ...` |
| AceTree export | `python -m m2ngan.tools.export_acetree_tifs ...` |
| AceTree rewrap | `python -m m2ngan.tools.rewrap_acetree_tifs ...` |
| Legacy NIfTI→TIFF API | `from m2ngan.utils.niigz3d_to_tiff2d import seperate_3dniigz_to_2dtif` |
| Package I/O | `from m2ngan.utils.data_io import nib_load, nib_save` |

Programmatic inference should use `M2NGANPredictor` / `m2ngan.workflows`, not the
old argparse wrappers.

## Compatibility shims (do not edit for features)

These files exist only so old command lines keep working. They re-export the
canonical modules above:

| Shim | Canonical module |
|---|---|
| `m2ngan/export_acetree_tifs.py` | `m2ngan.tools.export_acetree_tifs` |
| `m2ngan/rewrap_acetree_tifs.py` | `m2ngan.tools.rewrap_acetree_tifs` |
| `m2ngan/cd_to_segnuc.py` | `m2ngan.tools.cd_to_segnuc` |
| `m2ngan/utils/niigz3d_to_tiff2d.py` | delegates to `m2ngan.tools.export_acetree_tifs` |
| `m2ngan/Utils/niigz3d_to_tiff2d.py` | re-exports `m2ngan.utils.niigz3d_to_tiff2d` |
| `m2ngan/Utils/data_io.py` | re-exports `m2ngan.utils.data_io` |
| `m2ngan/Utils/utils.py` | re-exports `m2ngan.utils.utils` |

Feature work and bug fixes belong in `m2ngan/tools/`, `m2ngan/inference.py`,
`m2ngan/workflows.py`, and `m2ngan/utils/` only.

## Command migration from the old repository

| Previous m2nCGAN entry point | Integrated CellAtlas entry point |
|---|---|
| `run_mouse_mtmg_m2ngan.py` | `python -m cellatlas_workflow.cli run-m2ngan rawmemb ...` |
| `run_segcell_m2ngan.py` | `python -m cellatlas_workflow.cli run-m2ngan segcell ...` |
| `train.py` | `python -m m2ngan.train ...` |
| `cd_to_segnuc.py` | `python -m m2ngan.tools.cd_to_segnuc ...` |
| `export_acetree_tifs.py` | `python -m m2ngan.tools.export_acetree_tifs ...` |
| `rewrap_acetree_tifs.py` | `python -m m2ngan.tools.rewrap_acetree_tifs ...` |
| `Utils/data_io.py` | `m2ngan.utils.data_io` |
| `Utils/niigz3d_to_tiff2d.py` | `m2ngan.utils.niigz3d_to_tiff2d` or tools exporter |

The two inference commands are dataset-generic. Dataset-specific absolute paths
from the former wrappers are supplied through CLI arguments instead of being
kept in source files.

## Model artifacts and data

The migrated default checkpoint is stored at the ignored path:

```text
ckpts/m2nCGAN/experiment_name/latest_net_G_A_pre.pth
```

Its SHA-256 at migration time is:

```text
e2578e098c2611dd8f883f0ed03a25e9d88cc4509ba3d72a9d6d8ab5485c6d27
```

Datasets, generated images, discriminator checkpoints, and old experiment logs
were not copied into Git. Keep them under `DataSource/`, `OutputData/`, or
`ckpts/`, all of which are excluded from version control.

## Compatibility policy

- Existing `latest_net_G_A_pre.pth` weights are loaded strictly by the new API.
- AceTree export requires exactly `tifffile==2021.11.2`; the environment and
  runtime guard both enforce this known-working version.
- Case-sensitive `Utils/` remains only for historical scripts that still do
  `from Utils...`. New code must import `m2ngan.utils.*`.
- The historical `seperate_3dniigz_to_2dtif` functions remain importable and
  delegate to the shared exporter (including per-slice skip behaviour).
- Early one-off plotting / preprocessing scripts with hard-coded
  `/home/cimda/...` or Windows paths are retained under `m2ngan/` for version
  history. They are **not** integrated workflow entry points.
- The external checkout `/home/zelinli6/m2nCGAN` is not required by any
  integrated command and may remain as a read-only archive until real-data
  parity checks are finished.
