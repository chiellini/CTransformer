# Arabidopsis Four-Fold One-Shot Benchmark

Date: 2026-07-15

## Protocol

Four repeated one-shot folds were run on the four static Arabidopsis volumes. In
each fold, one complete volume and its instance labels were used for fine-tuning;
the other three complete volumes were held out for testing.

| Fold | Fine-tuning volume | Test volumes |
|---|---|---|
| 001 | 001 | 002, 003, 004 |
| 002 | 002 | 001, 003, 004 |
| 003 | 003 | 001, 002, 004 |
| 004 | 004 | 001, 002, 003 |

Test labels were not used for training, checkpoint selection, threshold selection,
or post-processing parameter selection. Metrics were first macro-averaged across
the three test volumes in each fold, then summarized across the four fold means.

### Model settings

- sTUNETr: initialized from `model_epoch_1000_edt6_sTUNETr.pth`; duplicated
  membrane input in both channels because Arabidopsis `RawNuc` is an exact copy of
  `RawMemb`; decoder/output fine-tuning for 120 steps, native `128^3` crops, learning
  rate `1e-5`.
- DMFNet_1ch: initialized from `ckpts/DMFNet/model_last.pth`; full-model fine-tuning
  for 120 steps, native `96^3` crops, learning rate `1e-4`.
- Cellpose3D: initialized from the bundled PNAS `boundary_plant` checkpoint;
  full-model fine-tuning for 80 steps, `64x96x96` crops, learning rate `1e-4`.
- sTUNETr and DMFNet used native-resolution Gaussian sliding-window inference and
  the same plant watershed. The membrane threshold was selected using only the
  fine-tuning volume; `min_distance=7` and `min_size=300` were fixed.
- Cellpose3D used native-resolution tiled inference and its flow post-processing
  with fixed thresholds (`fg=0.5`, `flow=0.8`). Flow trajectories were restricted
  to predicted foreground voxels; this preserves the intended algorithm while
  avoiding full-volume background trajectories.

## Results

Values are mean +/- sample standard deviation over four fold-level macro means.

| Method | Binary Dice | GT-macro instance IoU | Object F1@0.5 | PQ@0.5 | Boundary F1 (tol=1) | Relative count error |
|---|---:|---:|---:|---:|---:|---:|
| sTUNETr | 0.7253 +/- 0.0101 | 0.3865 +/- 0.0169 | 0.3797 +/- 0.0241 | 0.2367 +/- 0.0174 | 0.3432 +/- 0.0351 | 0.2550 +/- 0.0515 |
| DMFNet_1ch | 0.7551 +/- 0.0126 | 0.4342 +/- 0.0222 | 0.4380 +/- 0.0426 | 0.2740 +/- 0.0294 | 0.3842 +/- 0.0211 | 0.3777 +/- 0.0716 |
| DMFNet_1ch + train-calibrated post-processing | 0.7555 +/- 0.0127 | 0.4095 +/- 0.0245 | 0.5141 +/- 0.0393 | 0.3221 +/- 0.0274 | 0.3858 +/- 0.0214 | **0.0630 +/- 0.0315** |
| Cellpose3D | **0.9794 +/- 0.0038** | **0.7708 +/- 0.0111** | **0.7075 +/- 0.0155** | **0.5990 +/- 0.0148** | **0.8358 +/- 0.0125** | 0.5313 +/- 0.0530 |

Cellpose3D has the strongest segmentation and object-matching results in every
fold. Its object recall is high (`0.8940` mean), but precision is lower (`0.5865`)
and cell counts are overestimated, explaining the high relative count error.
DMFNet_1ch outperforms sTUNETr on overlap and object metrics, while sTUNETr has the
smaller count error.

### DMFNet post-processing refinement

The original DMFNet watershed systematically over-segmented all 12 held-out
cases. Its mean object precision was `0.3805`, versus recall `0.5186`, and its
mean relative count error was `0.3777`. A second, isolated output variant was
therefore calibrated without changing the network or overwriting the baseline.

For each fold, the existing train-volume boundary-Dice threshold was retained.
Only that fold's training labels were then used to search
`min_distance={7,9,11,13,15}`, `min_size={300,500,800,1200}`, and small-object
handling `{remove,merge}`. The lexicographic selection target was PQ@0.5, Object
F1@0.5, GT-macro instance IoU, and finally count error. Each marker-distance
candidate runs watershed once; all size candidates reuse its contingency table.
The selected settings were:

| Train fold | Threshold | Min distance | Min size | Small-object mode |
|---|---:|---:|---:|---|
| 001 | 232 | 11 | 1200 | merge |
| 002 | 232 | 11 | 1200 | merge |
| 003 | 224 | 11 | 1200 | remove |
| 004 | 224 | 13 | 1200 | merge |

On held-out data, Object F1 improved from `0.4380` to `0.5141`, PQ from
`0.2740` to `0.3221`, and relative count error fell from `0.3777` to `0.0630`.
Object F1 improved in all 12 cases. Binary Dice and boundary F1 remained nearly
unchanged. The explicit trade-off is that GT-macro instance IoU fell from
`0.4342` to `0.4095`: stronger seed suppression removes false fragments but also
merges some true neighboring cells. This variant is therefore detection/PQ
oriented rather than a universal improvement in every instance metric.

## Interpretation Limits

- There are only four biological volumes. Patches and individual cells are not
  independent test samples; the statistical unit remains the volume.
- Cellpose3D starts from a plant-meristem checkpoint, whereas sTUNETr and DMFNet
  start from the original CellAtlas domain. Its result therefore includes a
  relevant pretraining-domain advantage and is not a pure architecture comparison.
- NIfTI headers report unit voxel spacing, so distance targets and watershed
  parameters are voxel-based rather than calibrated physical distances.
- This benchmark tests one-labeled-volume adaptation. It does not estimate the
  performance of training on three volumes and testing on one.

## Artifacts

- Checkpoints: `ckpts/Arabidopsis_OneShot/`
- Fold predictions: `OutputData/Arabidopsis_OneShot/fold_train_*/`
- Refined DMFNet predictions: `OutputData/Arabidopsis_OneShot/fold_train_*/dmfnet_1ch_post/`
- Case metrics: `OutputData/Arabidopsis_OneShot/evaluation/per_case.csv`
- Fold metrics: `OutputData/Arabidopsis_OneShot/evaluation/per_fold.csv`
- Final summary: `OutputData/Arabidopsis_OneShot/evaluation/summary.csv`
- DMFNet before/after metrics: `OutputData/Arabidopsis_OneShot/evaluation_dmfnet_post/`
- Split manifest: `OutputData/Arabidopsis_OneShot/experiment_manifest.csv`
