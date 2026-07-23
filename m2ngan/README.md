# m2nGAN inside CellAtlas

This package is the maintained copy of the membrane-to-pseudo-nucleus model
previously kept in the separate `m2nCGAN` repository. Large datasets and model
artifacts are intentionally not versioned here.

The two similarly named directories serve different purposes:

- `m2ngan/` is the maintained Python package and workflow implementation.
- `m2nCGAN/` is the complete legacy source snapshot, including the historical
  top-level scripts and both `Utils/` and `utils/` trees.

See `docs/m2ngan_repository_merge.md` for the old-to-new command mapping and
migration policy.

The default inference checkpoint is:

```text
ckpts/m2nCGAN/experiment_name/latest_net_G_A_pre.pth
```

Run from the CellAtlas repository root:

```bash
# Raw membrane volumes to a canonical RawMemb + RawNuc running dataset
python -m cellatlas_workflow.cli run-m2ngan rawmemb \
  --input-root /path/to/input \
  --output-root /path/to/output \
  --device cuda:2

# CellAtlas SegCell volumes to generated and resized RawNuc volumes
python -m cellatlas_workflow.cli run-m2ngan segcell \
  --source-root /path/to/cellatlas/output \
  --device cuda:2
```

Additional interoperability tools remain separate modules so each stage can be
rerun independently:

```bash
python -m m2ngan.tools.cd_to_segnuc --help
python -m m2ngan.tools.export_acetree_tifs --help
python -m m2ngan.tools.rewrap_acetree_tifs --help
```

AceTree TIFF output is byte-format sensitive and requires exactly
`tifffile==2021.11.2`. Both `environment.yml` and the runtime tools enforce this
version; a mismatch stops before any TIFF is written.

The original m2nGAN license is preserved in `m2ngan/LICENSE`.
