# CellAtlas
Use spatial and temporal information of 2D C. elegans images stacks to push the more accurate cell segmentation and track to 550-cell stage.
# TODO list

[ ] New Confocal Images Segmentation
  [ ] Different Network Structure
    [*] DMFNet - 1.9 million parameters
    [ ] V-net - 66 million parameters
    [ ] 3DUnet - 700 million parameters
    [ ] StarDist - waiting to study
    [ ] automatically selecting network model
  [ ] Add Input Channel
    [*] raw nuc (green) channel
    [*] average distance from each pixel to its nearest 3 nuclei
    [ ] other potential biological or physical constrainst
  [ ] Validation
    [ ] build a training(labelled) dataset - guoye is contacting 
    [ ] label a later cell-stage embryo as validation
    [ ] validate on existing latest embryo (170704plc1p2_135_segCell.nii.gz)
    
[ ] Super-resolution Images Generation(label-free prediction)
  [ ] petral: OT-CycleGAN
    [*] environment setup
    [*] run test
    [ ] run on our microscopy data(format the data)
  [ ] FNet
  [ ] pix2pix
  [ ] CycleGAN

[ ] Old Confocal Images Segmentation and Morphological Analysis(CMap - 12 embryos to 550-cell stage)
  [*] re-generate volume, surface area, contact surface area with Alpha shape model
  [ ] generate volume, surface, and contact statistical csv file
  [ ] generate nucLoc.csv, lifespan*cells.txt and GUI data
  

# SOME USELESS
所谓C order，指的是行优先的顺序（Row-major Order)，即内存中同行的元素存在一起，而Fortran Order则指的是列优先的顺序（Column-major Order)，即内存中同列的元素存在一起。Pascal, C，C++，Python都是行优先存储的，而Fortran，MatLab是列优先存储的。
