# import other's package
import glob

import nibabel
import numpy as np
import argparse
import os
import random
import logging
import setproctitle

# # visualization
# from torchviz import make_dot, make_dot_from_trace

#  torch library
import torch
import torch.optim
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
import torch.nn
from torchmetrics.functional import jaccard_index
from torchmetrics.functional.classification import multiclass_f1_score
# ------------------import user's package-------------
import para_config.parser as parser_pack
from segmentation_utils.instance_segmentation import validate_test_evaluate_membrane2cell
from train_utils.show_train import Visualizer
import networks

from train_utils.validation_during_training import validate_segmentation_in_training

cudnn.benchmark = True  # let auto-tuner find the most efficient network (used in fixed network.)

# set parameters
this_parameters = argparse.ArgumentParser()
this_parameters.add_argument('-cfg', '--cfg', default='MEMBRANE_VALIDATE', required=True, type=str,
                             help='Your detailed configuration of the network')
this_parameters.add_argument('-gpu', '--gpu', default=[0,1], type=str,
                             help='support one GPU & multiple GPUs.')
this_parameters.add_argument('--show_image_freq', default=20, type=int, help="frequency of showing MembAndNuc")
this_parameters.add_argument('--show_loss_freq', default=5, type=int, help="frequency of showing loss")

## parse arguments
this_args = this_parameters.parse_args()
integrated_args = parser_pack.ParserUse(this_args.cfg, log='validate').add_args(this_args)
# integrated_args.gpu = list(integrated_args.gpu)

path_cpkts = integrated_args.makedir()

if integrated_args.show_image_freq > 0 or integrated_args.show_loss_freq > 0:
    visualizer = Visualizer(1)


def main():
    """
    :return:
    """

    # =====================================================
    #   set seed for randomization
    # =====================================================
    random.seed(integrated_args.seed)
    np.random.seed(integrated_args.seed)
    torch.manual_seed(integrated_args.seed)
    torch.cuda.manual_seed(integrated_args.seed)
    logging.info(str(integrated_args))

    # =====================================================
    #  construct network and resume network for validation
    # =====================================================
    if integrated_args.get('get_memb',False) and integrated_args.get('get_cell',False):
        best_memb_mse = None
        best_memb_nll = None
        best_memb_ce = None
        best_membrane_saved_model = None

        trained_model_path_list = glob.glob(os.path.join(integrated_args.validating_restore_path, '*.pth'))
        trained_model_path_list.sort()
        logging.info(trained_model_path_list)
        for validating_model_path in trained_model_path_list:
            # ====================================================================================================
            # go through the tranined model to select a best model for membrane and cell object segmentation
            # ====================================================================================================
            Network = getattr(networks, integrated_args.net)
            this_model = Network(**integrated_args.net_params)
            if torch.cuda.device_count() > 1 and len(integrated_args.gpu) > 1:
                print("Using", torch.cuda.device_count(), "GPUs!")
                # Set the device to the first GPU
                device = torch.device("cuda:0")
                # Create a model and move it to the first GPU
                this_network = this_model.to(device)
                # Use DataParallel to wrap the model and use multiple GPUs
                this_network = torch.nn.DataParallel(this_network)
            else:
                print("Using only one GPU")
                device = torch.device("cuda:" + str(integrated_args.gpu[0]) if torch.cuda.is_available() else "cpu")
                this_network = this_model.to(device)
            # ================load a trained network================================
            # ===================================
            # load the trained model
            # ===================================
            absolute_model_path = os.path.join(path_cpkts, validating_model_path)
            print("=" * 20 + "Loading parameters {}".format(absolute_model_path) + "=" * 20)
            assert os.path.isfile(absolute_model_path), "{} ".format(absolute_model_path) + "doesn't exist"
            check_point = torch.load(absolute_model_path)
            integrated_args.start_iter = check_point["iter"]
            this_network.load_state_dict(check_point["state_dict"])
            msg = ("Loaded trained model {}".format(absolute_model_path, check_point["iter"]))
            msg = "\n" + msg
            logging.info(msg)

            # todo : calculate the iou for binary segmentation and dice score for cell instance segmentation
            memb_mse, memb_nll, memb_ce = validate_segmentation_in_training(this_network, device, integrated_args,
                                                                            best_memb_mse)
            if best_membrane_saved_model is None:
                logging.info('best saved (membrane segmentation) model is {}'.format(str(absolute_model_path)))
                logging.info(
                    'this (membrane segmentation) loss: {}, {}, {}'.format(str(memb_mse), str(memb_nll), str(memb_ce)))
                best_membrane_saved_model = absolute_model_path
                best_memb_mse = memb_mse
                best_memb_nll = memb_nll
                best_memb_ce = memb_ce
            else:
                logging.info('currently (membrane segmentation) best loss:  {}, {}, {}'.format(str(best_memb_mse),
                                                                                               str(best_memb_nll),
                                                                                               str(best_memb_ce)))
                logging.info(
                    'this (membrane segmentation) loss: {}, {}, {}'.format(str(memb_mse), str(memb_nll), str(memb_ce)))
                if memb_mse < best_memb_mse:
                    logging.info(
                        'best saved model (membrane segmentation) changed from {} to {}'.format(
                            str(best_membrane_saved_model),
                            str(absolute_model_path)))
                    best_membrane_saved_model = absolute_model_path
                    best_memb_mse = memb_mse
                    best_memb_nll = memb_nll
                    best_memb_ce = memb_ce

            # ====================================================================================================
            # read the cell membrane segmentation in segMemb folder and process them to cell object segmentation
            # ====================================================================================================
            validate_test_evaluate_membrane2cell(integrated_args)
            # validate the seg cells from THIS model's seg membrane volume !
            saving_segCell_path = os.path.join('./OutputData', integrated_args.net + '_validating', 'SegCell')
            segCell_file_paths = glob.glob(saving_segCell_path)

            # todo: need to adjust the ground truth following the nucleus label distribution

            # todo : evualte it and log the results
            # todo : calculate the F1 (average), Hausdorff distance (weighted), Jaccard (weighted)

            Jaccard_index_list = []
            F1_score_list=[]
            Hausdorff_distance_list=[]
            for segCell_file_path in segCell_file_paths:
                embryo_name, tp = os.path.basename(segCell_file_path).split('_')[:2]

                prediction_segCell_volume = nibabel.load(segCell_file_path).get_fdata()
                gt_segCell_volume = nibabel.load(os.path.join(integrated_args.valid_data_dir, 'SegCell',
                                                              embryo_name + '_' + tp + '_segCell.nii.gz')).get_fdata()

                cell_number_this = len(np.unique(gt_segCell_volume))
                Jaccard_index_list.append(
                    int(tp) * jaccard_index(prediction_segCell_volume, gt_segCell_volume, task="multiclass",
                                            num_classes=cell_number_this, average='weighted'))
                F1_score_list.append(int(tp)*multiclass_f1_score(prediction_segCell_volume,gt_segCell_volume,
                                            num_classes=cell_number_this))
    elif integrated_args.get('get_cell',False):
        validate_test_evaluate_membrane2cell(integrated_args)
    else:
        print('DO NOTHING THIS STEP')


if __name__ == "__main__":
    main()
