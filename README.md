# CellAtlas
Use spatial and temporal information of 2D C. elegans images stacks to push the more accurate cell segmentation and track to 550-cell stage (even 650 cell).

## **CMap**: Old Confocal Images Segmentation and Morphological Analysis 
(CMap - 12 embryos to 550-cell stage, CShaper - compressed embryos to 350-cell stage)
* [X] re-generate volume, surface area, contact surface area with the Alpha shape model (20221215)
* [X] generate volume, surface, and contact statistical csv file (20221222)
* [X] generate nucLoc.csv, lifespan*cells.txt and GUI data (20221222)
* [X] do validation.
  * [X] watershed segmentation part for the VNet, Cellpose, 3D-UNet, StarDist (20230112)
  * [X] dice score, F1 score 
* [X] segmentation part figures.
  * [X] process figure (beautiful flowchart)
  * [X] network struture figure
* [X] comparison figure
  * [X] compared with Cellpose3D-2022, Omnipose-2022(working), StarDist3D-2020, 3DCellSeg-2022(working),CShaper(2020),VNet-CShaper(2022)
* [ ] writing
  * [X] mannual annotation and data augmentation 
  * [X] segmentation method
  * [ ] deviated cell detection
  * [ ] statistical analysis
  * [X] segmentation methods comparison
  
## Proposing Novel Segmentation Algorithm + Brief Biological Analysis: to a More Accurate Cell Shape Recognition and Better Understanding
* [X] Topology Loss Function
* [ ] Deconvolution with Topology and Nucleus Number
 [X] Training Data
  * [X] pre segment a training (labelled) dataset (20221222) - (71 training, 16 validating)
* [ ] Different Network Structure
  * [X] DMFNet - 1.9 million parameters (20221215)
  * [X] V-net - 66 million parameters (20230212)
  * [ ] 3DUnet - 7 million parameters (20230123)
  * [X] StarDist - using new image features (20230123)
  * [ ] nnUNet - super parameters automatically adjusting
  * [ ] ViT - 
  * [ ] Unetr - 
  * [X] SwinUnetr - really useful, 40% improvement of VNet
  * [ ] automatically selecting network model
* [ ] Add Input Channel
  * [X] raw nuc (green) channel (20221215)
  * [X] average distance from each pixel to its nearest 3 nuclei (20221215) why not use, it is physical constrain
  * [ ] other potential biological or physical constrainst
* [X] Validation
  * [X] get later cell-stage embryo as validation (old confocal images to 400-cell stage) (20221222)
  * [X] validate on existing latest embryo (after 150 cell stage .nii.gz)
* [ ] Criterion (General Loss Function, Dice Score, Hausdorff Distance )
  * [X] only membrane edt regression (20221215)
  * [ ] only membrane multiple class classification
  * [ ] both membrane and nuclei edt regression
  * [ ] both membrane and nuclei edt multiple class classification
  * [ ] 3 loss part: membrane, nuclei edt (Should use!!!), dice score, other shape descriptors (by zhaoke)
    

## New Confocal Images Segmentation

* [X] Training Data
  * [X] label the membrances- guoye is contacting (6 volume by new confocal images)

## (Deprecated) Super-resolution Images Generation (Label-free Prediction)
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


  

# SOME USELESS
所谓C order，指的是行优先的顺序（Row-major Order)，即内存中同行的元素存在一起，而Fortran Order则指的是列优先的顺序（Column-major Order)，即内存中同列的元素存在一起。Pascal, C，C++，Python都是行优先存储的，而Fortran，MatLab是列优先存储的。
