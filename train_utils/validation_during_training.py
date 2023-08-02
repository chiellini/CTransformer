import glob
import os

from data_utils import datasets
from torch.utils.data import DataLoader
import torch

from segmentation_utils.prediction import validating_seg_memb
from segmentation_utils.instance_segmentation import validate_membrane2cell
import networks


def validation_in_training(this_model,gpu_device,integrated_args,best_memb_mse):
    # =============================================================
    #  generating seg memb niigz files
    # =============================================================
    Dataset = getattr(datasets, integrated_args.valid_dataset_name)
    validation_dataset = Dataset(is_input_nuc_channel=integrated_args.is_input_nuc_channel,
                                 transforms=integrated_args.valid_transforms)
    validation_loader = DataLoader(
        dataset=validation_dataset,
        batch_size=1,
        shuffle=False,
        # collate_fn=test_set.collate, # control how data is stacked
        num_workers=1,
        pin_memory=True
    )
    print('data validationing ', validation_dataset.get_embryo_names(), len(validation_dataset))

    #  Prepare (or clear) in order to update all files
    saving_prediction_path = os.path.join('./OutputData', integrated_args.net + '_validating','SegMemb')
    if not os.path.exists(saving_prediction_path):
        os.makedirs(saving_prediction_path,exist_ok=True)

    # the file will save in the segMemb folder
    with torch.no_grad():
        mean_square_error_loss_avg,nll_error_loss_avg,cross_entropy_error_loss_avg=validating_seg_memb(
            validation_dataloader=validation_loader,  # dataset loader
            model=this_model,  # model
            gpu_device=gpu_device,
            savepath=saving_prediction_path,  # output folder
            embryo_names=validation_dataset.get_embryo_names(),
            current_best_memb_mse=best_memb_mse
            # snapsot=visualizer,  # whether keep snap
        )
    # =====================================================================================================


    # # todo : calculate the dice score
    # # read the binary segmentation in segMemb folder and process them
    # validate_membrane2cell(integrated_args)

    return mean_square_error_loss_avg, nll_error_loss_avg, cross_entropy_error_loss_avg

    # return 0,0,0