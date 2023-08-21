# import other's package
import glob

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
# from torchmetrics.functional import dice, cosine_similarity, mean_squared_log_error

# ------------------import user's package-------------
import para_config.parser as parser_pack
from train_utils.show_train import Visualizer
from train_utils import criterions
import networks
from data_utils import datasets
from data_utils.sampler import CycleSampler
from data_utils.data_util_func import init_fn
# from train_utils.loss_func import calTopoLoss
from train_utils.criterions import mse_loss, generalized_dice_loss
from train_utils.validation_during_training import validate_segmentation_in_training

cudnn.benchmark = True  # let auto-tuner find the most efficient network (used in fixed network.)

# set parameters
this_parameters = argparse.ArgumentParser()
this_parameters.add_argument('-cfg', '--cfg', default='WHOLE_VALIDATE', required=True, type=str,
                             help='Your detailed configuration of the network')
this_parameters.add_argument('-gpu', '--gpu', default=[0], type=str,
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

    if integrated_args.get('is_go_through_enhanced_network',False):
        # =====================================================
        #  construct network and resume network for validation
        # =====================================================
        best_memb_mse=None
        best_memb_nll=None
        best_memb_ce=None
        best_saved_model=None
        trained_model_path_list=glob.glob(os.path.join(integrated_args.validating_restore_path,'*.pth'))
        trained_model_path_list.sort()
        logging.info(trained_model_path_list)
        for validating_model_path in trained_model_path_list:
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
            Network = getattr(networks, integrated_args.net)  # select the network
            model = Network(**integrated_args.net_params)
            model = torch.nn.DataParallel(model).cuda()
            # ===================================
            # load the trained model
            # ===================================
            absolute_model_path=os.path.join(path_cpkts,validating_model_path)
            print("=" * 20 + "Loading parameters {}".format(absolute_model_path) + "=" * 20)
            assert os.path.isfile(absolute_model_path), "{} ".format(absolute_model_path) + "doesn't exist"
            check_point = torch.load(absolute_model_path)
            # integrated_args.start_iter = check_point["iter"]
            # model.load_state_dict(check_point["state_dict"])
            msg = ("Loaded trained model {}".format(absolute_model_path, check_point["iter"]))
            msg = "\n"+msg
            logging.info(msg)

            # todo : calculate the iou for binary segmentation and dice score for cell instance segmentation
            memb_mse, memb_nll, memb_ce = validate_segmentation_in_training(this_network, device, integrated_args, best_memb_mse)
            if best_saved_model is None:
                logging.info('best saved model is {}'.format(str(absolute_model_path)))
                logging.info('this loss: {}, {}, {}'.format(str(memb_mse), str(memb_nll), str(memb_ce)))
                best_saved_model = absolute_model_path
                best_memb_mse = memb_mse
                best_memb_nll = memb_nll
                best_memb_ce = memb_ce
            else:
                logging.info('currently best loss:  {}, {}, {}'.format(str(best_memb_mse), str(best_memb_nll), str(best_memb_ce)))
                logging.info('this loss: {}, {}, {}'.format(str(memb_mse), str(memb_nll), str(memb_ce)))
                if memb_mse < best_memb_mse:
                    logging.info('best saved model changed from {} to {}'.format(str(best_saved_model),str(absolute_model_path)))
                    best_saved_model = absolute_model_path
                    best_memb_mse = memb_mse
                    best_memb_nll = memb_nll
                    best_memb_ce = memb_ce

    # todo : do membrane to cell objects here; using watershed or improved watershed?



if __name__ == "__main__":
    main()
