# m2nGAN inside CellAtlas

Single CellAtlas source tree for the membrane-to-pseudo-nucleus model previously
kept in the separate `m2nCGAN` repository.

**Use the package APIs and `tools/` modules.** Top-level names such as
`export_acetree_tifs.py` are thin compatibility shims only.

See `docs/m2ngan_repository_merge.md` for the old-to-new command mapping and
single-source-of-truth policy. The former repository README is retained as
`README_legacy.md` for dataset-specific historical notes.

Default inference checkpoint:

```text
ckpts/m2nCGAN/experiment_name/latest_net_G_A_pre.pth
```

Run from the CellAtlas repository root in the `CellUNetr` environment:

```bash
# Raw membrane volumes → canonical RawMemb + RawNuc running dataset
python -m cellatlas_workflow.cli run-m2ngan rawmemb \
  --input-root /path/to/input \
  --output-root /path/to/output \
  --device cuda:2

# CellAtlas SegCell volumes → generated and resized RawNuc volumes
python -m cellatlas_workflow.cli run-m2ngan segcell \
  --source-root /path/to/cellatlas/output \
  --device cuda:2

# AceTree / CD tools (canonical modules)
python -m m2ngan.tools.cd_to_segnuc --help
python -m m2ngan.tools.export_acetree_tifs --help
python -m m2ngan.tools.rewrap_acetree_tifs --help
```

AceTree TIFF output is byte-format sensitive and requires exactly
`tifffile==2021.11.2`. Both `environment.yml` and the runtime tools enforce this
version; a mismatch stops before any TIFF is written.

Do **not** install `m2ngan/requirements.txt` over the CellAtlas environment; that
pin set is the old Python 3.7 standalone stack kept for historical reproduction.

The original m2nGAN license is preserved in `m2ngan/LICENSE`.
