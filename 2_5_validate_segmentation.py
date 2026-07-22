# import other's package
import glob

import nibabel
import numpy as np
import argparse
import os
import random
import logging
import multiprocessing as mp
# from multiprocessing import Process, Manager, Pool
from tqdm import tqdm

# # visualization
# from torchviz import make_dot, make_dot_from_trace

#  torch library
import torch
import torch.optim
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
import torch.nn

# ------------------import user's package-------------
import para_config.parser as parser_pack
from segmentation_utils.instance_segmentation import validate_test_evaluate_membrane2cell
from train_utils.show_train import Visualizer
import networks

from train_utils.validation_during_training import validate_memb_seg_assembly, validate_cell_seg_assembly
from utils.data_io import nib_load

cudnn.benchmark = True  # let auto-tuner find the most efficient network (used in fixed network.)

# set parameters
this_parameters = argparse.ArgumentParser()
this_parameters.add_argument('-cfg', '--cfg', default='MEMBRANE_VALIDATE', required=True, type=str,
                             help='Your detailed configuration of the network')
this_parameters.add_argument('--logging_suffix',  default='validate',type=str, help="logging")

this_parameters.add_argument('-gpu', '--gpu', default=[0, 1], type=str,
                             help='support one GPU & multiple GPUs.')
this_parameters.add_argument('--show_image_freq', default=20, type=int, help="frequency of showing MembAndNuc")
this_parameters.add_argument('--show_loss_freq', default=5, type=int, help="frequency of showing loss")


## parse arguments
this_args = this_parameters.parse_args()
integrated_args = parser_pack.ParserUse(this_args.cfg, log=this_args.logging_suffix).add_args(this_args)
# integrated_args.gpu = list(integrated_args.gpu)

# path_cpkts = integrated_args.makedir()

if integrated_args.is_connect_visdom and (integrated_args.show_image_freq > 0 or integrated_args.show_loss_freq > 0):
    visualizer = Visualizer(1)


def parse_gpu_ids(gpu_arg):
    if isinstance(gpu_arg, (list, tuple)):
        return [int(g) for g in gpu_arg]
    if isinstance(gpu_arg, str):
        gpu_str = gpu_arg.strip()
        if gpu_str.startswith('[') and gpu_str.endswith(']'):
            gpu_str = gpu_str[1:-1]
        gpu_ids = [int(g.strip()) for g in gpu_str.split(',') if g.strip()]
        return gpu_ids or [0]
    return [int(gpu_arg)]


def main():
    """NiigzValidateDataset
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
    gpu_ids = parse_gpu_ids(integrated_args.gpu)

    if integrated_args.get('get_memb', False):
        best_memb_mse = None
        best_memb_nll = None
        best_memb_ce = None
        best_membrane_saved_model = None

        best_cell_dice = None
        best_cell_jaccard = None
        best_cell_hd95 = None
        best_cell_saved_model = None

        trained_model_path_list = glob.glob(os.path.join(integrated_args.validating_restore_path, '*.pth'))
        trained_model_path_list.sort()
        logging.info(trained_model_path_list)
        # ====================================================================================================
        # go through the tranined model to select a best model for membrane and cell object segmentation
        # ====================================================================================================
        for validating_model_path in trained_model_path_list:
            # ======================================
            # load a trained network
            # ================================

            Network = getattr(networks, integrated_args.net)
            this_model = Network(**integrated_args.net_params)
            if torch.cuda.device_count() > 1 and len(gpu_ids) > 1:
                print("Using", torch.cuda.device_count(), "GPUs!")
                # Set the device to the first GPU
                device = torch.device("cuda:{}".format(gpu_ids[0]))
                # Create a model and move it to the first GPU
                this_network = this_model.to(device)
                # Use DataParallel to wrap the model and use multiple GPUs
                this_network = torch.nn.DataParallel(this_network)
            else:
                print("Using only one GPU")
                device = torch.device("cuda:" + str(gpu_ids[0]) if torch.cuda.is_available() else "cpu")
                this_network = this_model.to(device)
            # ===================================
            # load the trained model
            # ===================================
            absolute_model_path = validating_model_path
            print("=" * 20 + "Loading parameters {}".format(absolute_model_path) + "=" * 20)
            assert os.path.isfile(absolute_model_path), "{} ".format(absolute_model_path) + "doesn't exist"
            check_point = torch.load(absolute_model_path, weights_only=False)
            integrated_args.start_iter = check_point["iter"]
            this_network.load_state_dict(check_point["state_dict"])
            msg = ("Loaded trained model {}".format(absolute_model_path, check_point["iter"]))
            msg = "\n" + msg
            logging.info(msg)

            # todo : calculate the iou for binary segmentation and dice score for cell instance segmentation
            memb_mse, memb_nll, memb_ce, detail_error_dict = validate_memb_seg_assembly(this_network, device,
                                                                                        integrated_args)
            logging_str = '\n' + '======>' + os.path.basename(absolute_model_path) + ', the detail losses:'
            logging.info(logging_str)
            logging.info(str(detail_error_dict))
            if best_membrane_saved_model is None:
                logging.info(
                    'best mselog (membrane segmentation) model is {}'.format(os.path.basename(absolute_model_path)))
                logging.info(
                    'this (membrane segmentation) mselog, psnr, ce: {}, {}, {}'.format(str(memb_mse), str(memb_nll),
                                                                                       str(memb_ce)))
                best_membrane_saved_model = absolute_model_path
                best_memb_mse = memb_mse
                best_memb_nll = memb_nll
                best_memb_ce = memb_ce
            else:
                logging.info('currently (membrane segmentation) best mselog:  {}, {}, {}'.format(str(best_memb_mse),
                                                                                                 str(best_memb_nll),
                                                                                                 str(best_memb_ce)))
                logging.info(
                    'this (membrane segmentation) mselog, psnr, ce: {}, {}, {}'.format(str(memb_mse), str(memb_nll),
                                                                                       str(memb_ce)))
                if memb_mse < best_memb_mse:
                    logging.info(
                        'best mselog model (membrane segmentation) changed from {} to {}'.format(
                            str(best_membrane_saved_model),
                            str(os.path.basename(absolute_model_path))))
                    best_membrane_saved_model = absolute_model_path
                    best_memb_mse = memb_mse
                    best_memb_nll = memb_nll
                    best_memb_ce = memb_ce
                else:
                    logging.info(
                        'best saved model (membrane segmentation) still kept as{}'.format(
                            str(best_membrane_saved_model)))
            if integrated_args.get('get_cell', False):
                # ====================================================================================================
                # read the cell membrane segmentatidata validationingon in segMemb folder and process them to cell object segmentation
                # ====================================================================================================
                # use multiple process
                # generate the seg cell with the segmented membrane from this model
                validate_test_evaluate_membrane2cell(integrated_args)

                # ========================================================================================
                # validate the seg cells from THIS model's seg membrane volume !
                # ========================================================================================
                if integrated_args.get('workflow_step', None) == '2_VALIDATE':
                    # for validation during training
                    saving_segCell_path = os.path.join('./OutputData', integrated_args.net + '_validating', 'SegCell')
                elif integrated_args.get('workflow_step', None) == '5_FINAL_EVALUATE':
                    saving_segCell_path = os.path.join('./OutputData', integrated_args.net + '_final_evaluating', 'SegCell')
                else:
                    raise Exception('ERROR workflow_step parameter in yaml')

                segCell_file_paths = glob.glob(os.path.join(saving_segCell_path,'*segCell.nii.gz'))
                if len(segCell_file_paths) == 0:
                    logging.warning("No segCell files found under %s for model %s", saving_segCell_path, absolute_model_path)
                    continue

                evaluation_configs = []

                with mp.Manager() as this_manager:
                    seg_cell_error_list = this_manager.list()
                    this_lock = this_manager.Lock()
                    for segCell_file_path in segCell_file_paths:
                        embryo_name, time_point = os.path.basename(segCell_file_path).split('_')[:2]

                        config_tmp = {}
                        config_tmp['error_saving_list'] = seg_cell_error_list
                        config_tmp['process_lock'] = this_lock

                        config_tmp["embryo_name"] = embryo_name
                        config_tmp['time_point'] = time_point
                        config_tmp['path_pred_seg_cell'] = segCell_file_path
                        config_tmp['path_gt_seg_cell'] = os.path.join(
                            integrated_args.valid_data_dir, "SegCell",
                            embryo_name + '_' + time_point + "_segCell.nii.gz"
                        )

                        evaluation_configs.append(config_tmp)

                    max_workers = max(1, mp.cpu_count() // 2)
                    mp_workers = min(len(evaluation_configs), max_workers)
                    with mp.Pool(processes=mp_workers) as mpPool:
                        for _, _ in enumerate(mpPool.imap(validate_cell_seg_assembly, evaluation_configs)):
                            pass

                    logging.info(str(seg_cell_error_list))
                    seg_cell_error_list_local = list(seg_cell_error_list)
                cell_dice_list = []
                cell_jaccard_list = []
                cell_hd95_list = []
                weight_list = []
                for [embryo_name_tp,err1,err2,err3] in seg_cell_error_list_local:
                    segNuc_file = os.path.join(integrated_args.valid_data_dir, "SegNuc", embryo_name_tp + "_segNuc.nii.gz")
                    nucleus_number_cell = len(np.unique(nib_load(segNuc_file))) - 1
                    # nucleus_number_cell=1 # for multiple label objects comparison, the weight is in the average
                    cell_dice_list.append(err1 * nucleus_number_cell)
                    cell_jaccard_list.append(err2 * nucleus_number_cell)
                    cell_hd95_list.append(err3 * nucleus_number_cell)
                    weight_list.append(nucleus_number_cell)
                total_weight = sum(weight_list)
                if total_weight == 0:
                    logging.warning("No valid nucleus weights found for %s", absolute_model_path)
                    continue
                cell_dice = sum(cell_dice_list) / total_weight
                cell_jaccard = sum(cell_jaccard_list) / total_weight
                cell_hd95 = sum(cell_hd95_list) / total_weight

                if best_cell_saved_model is None:
                    logging.info(
                        'best dice (cell instance segmentation) model is {}'.format(validating_model_path))
                    logging.info(
                        'this (cell instance segmentation) dice, jaccard, hd95: {}, {}, {}'.format(str(cell_dice),
                                                                                                   str(cell_jaccard),
                                                                                                   str(cell_hd95)))
                    best_cell_saved_model = validating_model_path
                    best_cell_dice = cell_dice
                    best_cell_jaccard = cell_jaccard
                    best_cell_hd95 = cell_hd95
                else:
                    logging.info(
                        'currently (cell instance segmentation) best dice mode:  {}, {}, {}'.format(str(best_cell_dice),
                                                                                                    str(best_cell_jaccard),
                                                                                                    str(best_cell_hd95)))
                    logging.info(
                        'this (cell instance segmentation) dice, jaccard, hd95: {}, {}, {}'.format(str(cell_dice),
                                                                                                   str(cell_jaccard),
                                                                                                   str(cell_hd95)))
                    if cell_dice > best_cell_dice: # bigger dice is better
                        logging.info(
                            'best dice model (cell instance segmentation) changed from {} to {}'.format(
                                str(best_cell_saved_model),
                                str(validating_model_path)))
                        best_cell_saved_model = validating_model_path
                        best_cell_dice = cell_dice
                        best_cell_jaccard = cell_jaccard
                        best_cell_hd95 = cell_hd95
                    else:
                        logging.info('best dice model (cell instance segmentation) still kept as{}'.format(
                            str(best_cell_saved_model)))

    elif integrated_args.get('get_cell', False):
        validate_test_evaluate_membrane2cell(integrated_args)
    else:
        print('DO NOTHING THIS STEP')


if __name__ == "__main__":
    main()
