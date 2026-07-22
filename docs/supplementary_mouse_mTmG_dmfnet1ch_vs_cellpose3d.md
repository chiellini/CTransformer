# Supplementary Note: Mouse mTmG Segmentation Comparison

## CTransformer (DMFNet_1ch) versus Cellpose3D

We compared the CTransformer DMFNet_1ch membrane-segmentation workflow with
Cellpose3D on the mouse mTmG embryo time series. The series contains 117
annotated time points. Both methods were initialized from their respective
pretrained checkpoints and fine-tuned using the same 12 time points sampled at
an interval of 10: 001, 011, 021, 031, 041, 051, 061, 071, 081, 091, 101, and
111. The remaining 105 time points were held out from fine-tuning and used for
all reported quantitative comparisons.

DMFNet_1ch received the membrane channel as a single input channel and
predicted a membrane representation that was converted to cell instances using
the standard CellAtlas graph-based watershed procedure. Cellpose3D received the
same single-channel input and produced foreground and three-dimensional flow
maps; its native flow-based post-processing generated the final cell instances.
All results below were computed from the final `SegCell` label volumes.

### Evaluation

Foreground Dice and IoU were calculated after binarizing instance labels
(`label > 0`). For instance-level metrics, predicted and reference cells were
matched one-to-one with the Hungarian algorithm using maximum IoU. Instance Dice
and instance IoU were then averaged over reference cells; an unmatched reference
cell received a score of zero. Cell-count error is the mean signed difference
between the predicted and reference cell counts.

### Quantitative Results

**Table Sx.** Performance on 105 mouse mTmG time points not used for
fine-tuning. Values are means across time points.

| Method | Foreground Dice | Foreground IoU | Instance Dice | Instance IoU | Predicted cells | Reference cells | Cell-count error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CTransformer (DMFNet_1ch) | 0.9356 | 0.8794 | 0.9101 | 0.8409 | 10.99 | 9.67 | +1.32 |
| Cellpose3D | 0.9033 | 0.8281 | 0.8458 | 0.7692 | 14.14 | 9.67 | +4.48 |

DMFNet_1ch improved instance Dice by 0.0644 and instance IoU by 0.0717
relative to Cellpose3D. Cellpose3D also predicted substantially more instances
than present in the reference annotations, consistent with over-segmentation in
this dataset. Thus, under the shared fine-tuning split and CellAtlas instance
evaluation protocol, CTransformer (DMFNet_1ch) provided the stronger standalone
segmentation result for mouse mTmG data.

This comparison evaluates one mouse embryo time series and its specified
fine-tuning/inference settings. It supports a method choice for this workflow;
it does not establish that either model is universally superior across imaging
modalities, organisms, or annotation protocols.

### Reproducibility Files

- Split manifest: `DataSource/Other Oganism Datasets/Mouse_mTmG_FinetuneData_split10/mouse_mTmG_split10_manifest.csv`
- Per-time-point results: `OutputData/Mouse_mTmG_split10_holdout_accuracy/mouse_split10_holdout_per_timepoint.csv`
- Summary table source: `OutputData/Mouse_mTmG_split10_holdout_accuracy/mouse_split10_holdout_summary.csv`
- Evaluation script: `evaluate_mouse_split10_holdout.py`
- DMFNet_1ch inference configuration: `para_config/3_DMFNet_1ch_running_mouse_mTmG_finetuned.yaml`
- Cellpose3D inference configuration: `para_config/3_Cellpose3D_mouse_mTmG_finetuned_preview.yaml`
