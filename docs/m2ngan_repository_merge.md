# m2nGAN repository merge

`CellAtlas` is now the source of truth for maintained m2nGAN code. The model,
training entry point, inference workflows, and AceTree interoperability tools
live under `m2ngan/` and share the CellAtlas environment and version history.

The complete source tree from the former repository is also preserved under
`m2nCGAN/`. This includes its top-level processing and plotting scripts,
`Utils/`, `utils/`, `models/`, `options/`, `lineage_stat/`, documentation, and
reference images. The nested copy is not a second Git repository: its `.git/`,
datasets, checkpoints, IDE state, caches, and generated NIfTI/TIFF files are
excluded. Use `m2ngan/` for maintained workflows and `m2nCGAN/` when an older
dataset still depends on a legacy script that has not yet been promoted.

## Command migration

| Previous m2nCGAN entry point | Integrated CellAtlas entry point |
|---|---|
| `run_mouse_mtmg_m2ngan.py` | `python -m cellatlas_workflow.cli run-m2ngan rawmemb ...` |
| `run_segcell_m2ngan.py` | `python -m cellatlas_workflow.cli run-m2ngan segcell ...` |
| `train.py` | `python -m m2ngan.train ...` |
| `cd_to_segnuc.py` | `python -m m2ngan.tools.cd_to_segnuc ...` |
| `export_acetree_tifs.py` | `python -m m2ngan.tools.export_acetree_tifs ...` |
| `rewrap_acetree_tifs.py` | `python -m m2ngan.tools.rewrap_acetree_tifs ...` |
| `Utils/data_io.py` | `m2ngan.utils.data_io` |
| `Utils/niigz3d_to_tiff2d.py` | `m2ngan.utils.niigz3d_to_tiff2d` (legacy API) or `python -m m2ngan.tools.export_acetree_tifs ...` |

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
- The old `Utils/` and `utils/` trees contained byte-identical `data_io.py`
  files. Both paths remain in the legacy `m2nCGAN/` snapshot, while the
  maintained package has one canonical module at `m2ngan/utils/data_io.py`.
- The historical `seperate_3dniigz_to_2dtif` functions remain importable from
  `m2ngan.utils.niigz3d_to_tiff2d` and delegate to the maintained exporter.
- `M2NGANPredictor` is the shared programmatic interface; new dataset wrappers
  should call it rather than importing legacy argparse scripts.
- The former `/home/zelinli6/m2nCGAN` checkout is no longer required by any
  integrated command. It can remain as a read-only archive until real datasets
  have been checked against the migrated workflows.
- Early one-off plotting scripts with hard-coded `/home/cimda/...` paths are
  retained in `m2nCGAN/` for version history but are not maintained workflow
  entry points. Equivalent analysis belongs in CellAtlas workflow or revision
  modules when it is needed again.
