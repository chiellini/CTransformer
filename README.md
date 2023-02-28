# CellAtlas

This project is started by Dr. CAO and continued by Zelin. The aim of this repository is to build an effective and novel method for 3D living cells segmentation. We work on animal C. elegans, a transparent worm living in soil, to learn the cell development of living embryos. We are trying to push the limitaitons of the segmentation accuracy for every cell at every embryo at every minute.

For now, we are using spatial and temporal information of 2D C. elegans images stacks to push the more accurate cell segmentation and track to 550-cell stage (before it hatches).


# TODO list

## New Segmentation Algorithm
* [ ] Multiple Channel
  * [X] raw nuc (green) channel (20221215)
  * [X] average distance from each pixel to its nearest 3 nuclei (20221215)
  * [ ] topology features (persistent homology) channel
  * [ ] previous and next frame raw images channel
  * [ ] other potential biological or physical constrainst
* [ ] Topology Loss Function
* [ ] Evaluation

## New Confocal Images Segmentation
* [ ] Training Data
  * [X] pre segment a training (labelled) dataset (20221222)
  * [ ] label the membrances
    * [ ] generate 20221012plc1p1 100-, 200-,300-, 400-, 500-, and 550-cell stage embryos for labelling
    * [ ] check the labelled embryos
    * [ ] freeze the labelled 20221012plc1p1 data 
* [ ] Different Network Structure
  * [X] DMFNet - 1.9 million parameters (20221215)
  * [X] V-net - 66 million parameters (20230212)
  * [X] 3DUnet - 700 million parameters (20230123)
  * [ ] automatically selecting network model
* [ ] Validation
  * [X] get later cell-stage embryo as validation (old confocal images to 400-cell stage) (20221222)
  * [ ] validate on existing latest embryo (after 150 cell stage .nii.gz)
* [ ] Criterion (General Loss Function, Dice Score, Hausdorff Distance)
  * [X] only membrane edt regression (20221215)
  * [ ] only membrane multiple class classification
  * [ ] both membrane and nuclei edt regression
  * [ ] both membrane and nuclei edt multiple class classification
  * [ ] 3 loss part: membrane, nuclei edt, avearage distance from pixel to nearest 3 nuclei
    
## Super-resolution Images Generation (Label-free Prediction)
* [ ] denoising part
  * [ ] MEM
* [X] petral: OT-CycleGAN
  * [X] environment setup (20221215)
  * [X] run test (20221215)
  * [X] train on our microscopy data (20221222)
  * [X] test on our microscopy data (20230105)
* [ ] FNet
* [ ] pix2pix
* [ ] CycleGAN
* [ ] post process:
  * [ ] histogram equalization
* [ ] Deconvolution with Topology and Nucleus Number

