# CellAtlas
Use spatial and temporal information of 2D C. elegans images stacks to push the more accurate cell segmentation and track to 550-cell stage.
# TODO list

## New Confocal Images Segmentation
* [ ] Training Data
  * [X] pre segment a training(labelled) dataset (20221222)
  * [ ] label the membrances- guoye is contacting
* [ ] Different Network Structure
  * [X] DMFNet - 1.9 million parameters (20221215)
  * [ ] V-net - 66 million parameters
  * [ ] 3DUnet - 700 million parameters
  * [ ] StarDist - waiting to study
  * [ ] automatically selecting network model
* [ ] Add Input Channel
  * [X] raw nuc (green) channel (20221215)
  * [X] average distance from each pixel to its nearest 3 nuclei (20221215)
  * [ ] other potential biological or physical constrainst
* [ ] Validation
  * [X] get later cell-stage embryo as validation - (old confocal images 400-cell stage) (20221222)
  * [ ] validate on existing latest embryo (after 150 cell stage .nii.gz)
* [ ] Criterion (Loss function, Dice score, Hisforcxxx distance )
  * [X] only membrane edt regression (20221215)
  * [ ] only membrane multiple class classification
  * [ ] both membrane and nuclei edt regression
  * [ ] both membrane and nuclei edt multiple class classification
  * [ ] 3 loss part: membrane, nuclei edt, avearage distance from pixel to nearest 3 nuclei
    
## Super-resolution Images Generation(label-free prediction)
* [ ] petral: OT-CycleGAN
  * [X] environment setup (20221215)
  * [X] run test (20221215)
  * [X] TRAIN on our microscopy data(format the data) (20221222)
  * [ ] TEST on our microscopy data(format the data) 
* [ ] FNet
* [ ] pix2pix
* [ ] CycleGAN

## Old Confocal Images Segmentation and Morphological Analysis(CMAP Paper)
(CMap - 12 embryos to 550-cell stage, CShaper - compressed embryos to 350-cell stage)
* [X] re-generate volume, surface area, contact surface area with Alpha shape model (20221215)
* [X] generate volume, surface, and contact statistical csv file (20221222)
* [X] generate nucLoc.csv, lifespan*cells.txt and GUI data (20221222)
* [ ] do validation.
* [ ] segmentation part figures.
  

# SOME USELESS
所谓C order，指的是行优先的顺序（Row-major Order)，即内存中同行的元素存在一起，而Fortran Order则指的是列优先的顺序（Column-major Order)，即内存中同列的元素存在一起。Pascal, C，C++，Python都是行优先存储的，而Fortran，MatLab是列优先存储的。
