# Cellpose3D

This repository contains code used for the 3D Cellpose approach proposed in a [Preprint](https://arxiv.org/abs/2105.00794), which is an extension of the approach proposed by [Stringer et al.](https://doi.org/10.1038/s41592-020-01018-x).

Integrations are also available for the open-source applications [XPIWIT](https://github.com/stegmaierj/XPIWITPipelines) and [MorphographX](https://morphographx.org/), which allow an application of the proposed extension from graphical user interfaces without programming knowledge.

If you use this code, please cite:<br>
<b>D. Eschweiler, R. S. Smith, J. Stegmaier, 
"Robust 3D Cell Segmentation: Extending the View of Cellpose", arXiv:2105.00794, 2021.</b>
```
@article{eschweiler2021cellpose3d,
  title={Robust 3D Cell Segmentation: Extending the View of Cellpose},
  author={Eschweiler, Dennis and Smith, Richard S. and Stegmaier, Johannes},
  journal={arXiv preprint arXiv:2105.00794},
  year={2021}
}
```


### Data Preparation
The data needs to be in a hdf5 format containing image data for the network input and gradient information as output.
The data is assumed to be in a structure similar to the following schematic.

`-|data_root`<br>
`----|experiment1`<br>
`--------|images_as_tif`<br>
`--------|masks_as_tif`<br>
`----|experiment2`<br>
`--------|images_as_tif`<br>
`--------|masks_as_tif`<br>

To prepare your own data, proceed as explained in the following steps:
1. Convert the data using `utils.h5_converter.prepare_images` and `utils.h5_converter.prepare_masks` to prepare image and mask data, respectively.
2. Create a .csv filelist using `utils.csv_generator.create_csv`, while the input is assumed to be a list of tuples containing image-mask pairs -> <br>
`[('experiment1/images_converted/im_1.h5', 'experiment1/masks_converted/mask_1.h5'),`<br>
  `...,`<br>
  `('experiment2/images_converted/im_n.h5', 'experiment2/masks_converted/mask_n.h5')]`<br>
  
  
### Training and Application
For training and application use the provided scripts and make sure to adjust the data paths in the `models.UNet3D_cellpose` accordingly. Processing steps include:<br>
1. [Optional] Training the network using `train_network.py`.
2. Apply the network to the image data to predict gradient maps and foreground segmentation using `apply_network.py`. 
3. Apply the post-processing steps to the network prediction to reconstruct instance segmentations using `apply_cellpose.py`.



### CellAtlas Quick Fine-Tuning and Inference

This local checkout also contains helper scripts for the CellAtlas experiments. The detailed appendix is in `appendix_cellpose3d_finetuning.md`.

Prepare a small CellAtlas HDF5 subset from NIfTI volumes:

```bash
python scripts/prepare_quick_cellatlas.py --overwrite
```

Run quick fine-tuning from the provided Cellpose3D checkpoint:

```bash
python scripts/quick_finetune_cellpose3d.py
```

The fine-tuned checkpoint is saved to:

```text
results/cellatlas_quick_finetuned.pt
```

Run full Cellpose3D flow-based inference and evaluation on the CellAtlas evaluation split:

```bash
python scripts/evaluate_cellatlas_eval_full_cellpose.py --skip-existing
```

The full evaluation outputs are saved under:

```text
results/cellatlas_eval_full_cellpose/
```

Run full Cellpose3D segmentation for the complete `200113plc1p2` time series:

```bash
python scripts/segment_cellatlas_series_full_cellpose.py --skip-existing
```

The time-series segmentation outputs are saved under:

```text
results/200113plc1p2_full_cellpose/SegCell/
```

Each output NIfTI uses `0` for background and positive integer labels for predicted cell instances.
