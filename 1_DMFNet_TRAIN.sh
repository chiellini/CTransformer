#!/bin/sh
#SBATCH --job-name=1_DMFNet_TRAIN

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --ntasks-per-node=2
#SBATCH --gpus-per-node=2
python 1_train_segmentation.py --cfg 1_DMFNet_TRAIN
