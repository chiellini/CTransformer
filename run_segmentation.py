#  import dependency library
import os
import argparse
import logging
import random
import shutil
import numpy as np
import torch
import setproctitle
import torch.optim
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader

#  import user's library
import networks
from data_utils import datasets
import para_config.parser as parser_pack
from segmentation_utils.prediction import testing_multiple_tiler_seg_memb
from segmentation_utils.instance_segmentation import test_membrane2cell


# validate the model on validation dataset

cudnn.benchmark = True  # https://zhuanlan.zhihu.com/p/73711222 to accelerate the network
path = os.path.dirname(__file__)

parser = argparse.ArgumentParser()
parser.add_argument("--cfg", default="PREDICTION", type=str, help="Specify experiment parameter file")
parser.add_argument("--mode", default=1, type=int, help="0 -- cross-validation on the training set;"
                                                        "1 -- validating on the validation set")
parser.add_argument("--gpu", default="0", type=str, help="GPUs used for training")
parser.add_argument("--ckpts", default="./ckpts", type=str, help="Training model directory")
parser.add_argument("--suffix", default="*.nii.gz", type=str, help="Suffix used fo filter data")
parser.add_argument("--save_format", default="nii", type=str, help="Format of saved file")

## parse arguments
integrated_args = parser.parse_args()
integrated_args = parser_pack.ParserUse(integrated_args.cfg, log="validation").add_args(integrated_args)

# trained model
integrated_args.gpu = str(integrated_args.gpu)


# integrated_args.resume = integrated_args.trained_model


# =========================================================
#  main program for prediction
# =========================================================
def main():
    setproctitle.setproctitle(integrated_args.cfg)
    # print(integrated_args.gpu)
    # os.environ["CUDA_VISIBLE_DEVICES"] = integrated_args.gpu
    # devices = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # print(devices)
    assert torch.cuda.is_available(), "GPU is needed for prediction"


    # =============================================================
    #  set seeds for randomization in .yaml
    # =============================================================
    torch.manual_seed(integrated_args.seed)
    torch.cuda.manual_seed(integrated_args.seed)
    random.seed(integrated_args.seed)
    np.random.seed(integrated_args.seed)

    # ==============================================================
    # start to predict the inconstant eggshell (prediction, binary segmentation)
    # =============================================================
    if integrated_args.get_memb_bin:
        # # get membrane binary shell
        # test_folder_attributes = dict(root=integrated_args.predict_data_path, is_nuc_labelled=integrated_args.is_nuc_labelled, is_mem_labelled=False)
        # # nii.gz to pickle, make it easier to read in neural network
        # data_pkl_loader(test_folder_attributes, embryo_names=integrated_args.predicting_embryos,
        #                 max_times=integrated_args.max_times)
        # =============================================================
        #  construct network model
        # CShaper: DMFNet?
        # CMap: MDFNetBin?
        # =============================================================
        Network = getattr(networks, integrated_args.net)  # select the network
        model = Network(**integrated_args.net_params)
        model = torch.nn.DataParallel(model).cuda()
        # ===================================
        # load the trained model
        # ===================================
        print("=" * 20 + "Loading parameters {}".format(integrated_args.trained_model) + "=" * 20)
        assert os.path.isfile(integrated_args.trained_model), "{} ".format(
            integrated_args.trained_model) + "doesn't exist"
        check_point = torch.load(integrated_args.trained_model)
        integrated_args.start_iter = check_point["iter"]
        model.load_state_dict(check_point["state_dict"])
        msg = ("Loaded trained model {}".format(integrated_args.trained_model, check_point["iter"]))
        msg = msg + "\n" + str(integrated_args)
        logging.info(msg)

        # =============================================================
        #    set data loader
        # =============================================================

        # root_path = integrated_args.predict_data_path
        # is_scoring = False

        # if integrated_args.get_memb_bin or integrated_args.get_cell:
        #     if integrated_args.test_embryos is None:
        #         integrated_args.test_embryos = [name for name in os.listdir(root_path) if os.path.isdir(os.path.join(root_path, name))]
        Dataset = getattr(datasets, integrated_args.dataset_name)
        test_set = Dataset(root=integrated_args.predict_data_path,
                           membrane_names=integrated_args.predicting_embryos,
                           max_times=integrated_args.max_times,
                           for_train=False,
                           transforms=integrated_args.test_transforms)
        test_loader = DataLoader(
            dataset=test_set,
            batch_size=1,
            # shuffle=True,
            # collate_fn=test_set.collate, # control how data is stacked
            num_workers=10,
            pin_memory=True
        )
        print('data validationing ', test_set.get_embryo_names(),len(test_set),'raw size', test_set.get_raw_size())

        # =============================================================
        #  begin prediction
        # =============================================================
        #  Prepare (or clear) in order to update all files
        saving_prediction_path=os.path.join('./OutputData', integrated_args.net+'_testing')
        if not os.path.exists(saving_prediction_path):
            os.mkdir(saving_prediction_path)
        logging.info("-" * 50)
        logging.info(msg)

        # the file will save in the segMemb folder
        with torch.no_grad():
            testing_multiple_tiler_seg_memb(
                test_dataloader=test_loader,  # dataset loader
                model=model,  # model
                savepath=saving_prediction_path,  # output folder
                embryo_names=test_set.get_embryo_names(),  # stack name lists
                # snapsot=visualizer,  # whether keep snap
                tiler_shape=integrated_args.get('tiler_shape',None),
                tiler_overlap=integrated_args.get('tiler_overlap',None),
                output_size=integrated_args.get('output_size',test_set.get_raw_size())
            )

    if integrated_args.get_cell:
        # read the binary segmentation in segMemb folder and process them
        test_membrane2cell(integrated_args)


if __name__ == "__main__":
    main()
