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
from segmentation_utils.prediction import validating_seg_memb
from segmentation_utils.post_prediction import validate_membrane2cell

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
parser.add_argument("--save_format", default="nii.gz", type=str, help="Format of saved file")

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
    os.environ["CUDA_VISIBLE_DEVICES"] = integrated_args.gpu
    assert torch.cuda.is_available(), "CPU is needed for prediction"

    # =============================================================
    #  set seeds for randomization in TRAIN_TEST.yaml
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
        validation_dataset = Dataset(root=integrated_args.validate_data_path,
                           transforms=integrated_args.test_transforms,
                           suffix=integrated_args.suffix)
        validation_loader = DataLoader(
            dataset=validation_dataset,
            batch_size=1,
            shuffle=False,
            # collate_fn=test_set.collate, # control how data is stacked
            num_workers=1,
            pin_memory=True
        )
        print('data validationing ', validation_dataset.get_embryo_names(),len(validation_dataset),'raw size', validation_dataset.get_raw_size())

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
            validating_seg_memb(
                validation_dataloader=validation_loader,  # dataset loader
                model=model,  # model
                savepath=saving_prediction_path,  # output folder
                embryo_names=validation_dataset.get_embryo_names(),
                # snapsot=visualizer,  # whether keep snap
                output_size=validation_dataset.get_raw_size(),
            )

    if integrated_args.get_cell:
        # read the binary segmentation in segMemb folder and process them
        validate_membrane2cell(integrated_args)


if __name__ == "__main__":
    main()
