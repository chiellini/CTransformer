# Adaptive Method Backups

This folder contains external or backup methods that can be used as adaptive
sources without mixing their code into the main CTransformer modules.

## Cellpose3D

`cellpose3d/` is a vendored copy of the local `../Cellpose3D` project, including
its Apache-2.0 license, model code, helper scripts, and available checkpoints.
Use `run_cellpose3d_adaptive.py` from the repository root to run it against the
CellAtlas running layout and export:

- `<output>/<embryo>/SegCell/<embryo>_<tp>_segCell.nii.gz`
- `<output>/<embryo>/SegMemb/<embryo>_<tp>_segMemb.nii.gz`

The `SegMemb` files are pseudo-membrane maps derived from Cellpose3D instance
boundaries so the existing adaptive scorer can treat Cellpose3D as a backup
candidate source.
