# Appendix: Cellpose3D Fine-Tuning and Evaluation on CellAtlas

## Cellpose3D Fine-Tuning and Evaluation

To evaluate whether Cellpose3D can be adapted to the CellAtlas membrane segmentation data, we cloned the official Cellpose3D implementation from `stegmaierj/Cellpose3D` and performed a quick fine-tuning experiment using the CellAtlas `TrainingandEvaluation` dataset. The source data were located under:

```text
/home/cimda/Documents/disk1/zelinli_code/CellAtlas/DataSource/TrainingandEvaluation
```

The training subset was prepared from `training/RawMemb` as input images and `training/SegCell` as instance-level cell masks. Because Cellpose3D expects HDF5 inputs with a foreground/distance channel and three flow channels, the CellAtlas NIfTI volumes were converted into HDF5 files with `data/image`, `data/distance`, `data/flow_x`, `data/flow_y`, and `data/flow_z` groups. A small quick-training subset was used for this experiment: 4 training volumes and 1 validation volume.

Fine-tuning was initialized from the Cellpose3D checkpoint:

```text
/home/cimda/Documents/disk1/zelinli_code/Cellpose3D/epoch=999.ckpt
```

The original Cellpose3D training script depends on an older `pytorch_lightning` API, so a lightweight PyTorch fine-tuning script was used instead. The model architecture was kept consistent with Cellpose3D: a 3D U-Net with one input channel and four output channels, corresponding to foreground and three flow components. The quick fine-tuning used 10 optimization steps, patch size `(32, 64, 64)`, batch size 1, and learning rate `1e-4`. The resulting checkpoint was saved as:

```text
/home/cimda/Documents/disk1/zelinli_code/Cellpose3D/results/cellatlas_quick_finetuned.pt
```

For evaluation, all 16 volumes in `evaluation/RawMemb` were processed. Inference was performed with tiled 3D patches of size `(64, 128, 128)` and stride `(48, 96, 96)`. The full Cellpose3D post-processing was then applied: the network-predicted foreground and flow maps were used by the Cellpose3D flow-based instance reconstruction procedure to generate cell instance labels. This full post-processing is important; a simple connected-component post-processing merges many touching cells into large foreground regions and is not suitable for instance-level evaluation.

The final instance predictions were compared against `evaluation/SegCell`. Metrics were computed using the CellAtlas-style instance evaluation: predicted labels were first matched/remapped to ground-truth cell labels, then Dice and IoU/Jaccard were computed per cell and averaged with weighting by the number of ground-truth instances. Binary Dice and IoU were also reported by collapsing all cell labels into foreground versus background.

The full Cellpose3D evaluation outputs are stored under:

```text
/home/cimda/Documents/disk1/zelinli_code/Cellpose3D/results/cellatlas_eval_full_cellpose
```

The main scripts used in this experiment are:

```text
scripts/prepare_quick_cellatlas.py
scripts/quick_finetune_cellpose3d.py
scripts/evaluate_cellatlas_eval_full_cellpose.py
```

## Summary Table

| Item | Setting / Result |
|---|---|
| Method | Cellpose3D with quick fine-tuning on CellAtlas |
| Pretrained checkpoint | `Cellpose3D/epoch=999.ckpt` |
| Fine-tuning data | CellAtlas `training/RawMemb` + `training/SegCell` |
| Fine-tuning subset | 4 training volumes, 1 validation volume |
| Fine-tuning target | Foreground/distance + 3D flow channels |
| Fine-tuning steps | 10 steps |
| Fine-tuning patch size | `(32, 64, 64)` |
| Batch size | 1 |
| Learning rate | `1e-4` |
| Fine-tuned checkpoint | `Cellpose3D/results/cellatlas_quick_finetuned.pt` |
| Evaluation data | 16 volumes from CellAtlas `evaluation/RawMemb` |
| Evaluation ground truth | CellAtlas `evaluation/SegCell` |
| Inference patch size | `(64, 128, 128)` |
| Inference stride | `(48, 96, 96)` |
| Post-processing | Full Cellpose3D flow-based instance reconstruction |
| Output directory | `Cellpose3D/results/cellatlas_eval_full_cellpose` |
| CellAtlas-style instance Dice | `0.715295` |
| CellAtlas-style instance IoU / Jaccard | `0.616615` |
| Binary Dice | `0.914620` |
| Binary IoU | `0.843750` |
| Per-sample metrics | `cellatlas_eval_full_metrics.csv` |
| Summary metrics | `cellatlas_eval_full_summary.csv` |

## Notes

The high binary Dice and IoU indicate that the fine-tuned Cellpose3D model can identify the overall cell-containing foreground region reasonably well. The lower instance-level Dice and IoU indicate that separating touching cells remains more difficult. This gap is expected because binary evaluation only measures foreground overlap, while instance-level evaluation penalizes cell merges, splits, and incorrect cell boundaries.
