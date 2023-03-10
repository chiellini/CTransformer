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
from data_utils.preprocess import data_pkl_loader
from segmentation_utils.prediction import validate

# ==================================================================
# run the segmentation on the embryo (complete time points of embryos)
# ==================================================================
cudnn.benchmark = True  # https://zhuanlan.zhihu.com/p/73711222 to accelerate the network
path = os.path.dirname(__file__)

parser = argparse.ArgumentParser()
parser.add_argument("--cfg", default="PREDICTION", type=str, help="Specify experiment parameter file")
parser.add_argument("--mode", default=2, type=int, help="0 -- cross-validation on the training set;"
                                                        "1 -- validing on the validation set"
                                                        "2 -- testing on the testing set")
parser.add_argument("--gpu", default="0", type=str, help="GPUs used for training")
parser.add_argument("--ckpts", default="./ckpts", type=str, help="GPUs used for training")
parser.add_argument("--suffix", default="*.pkl", type=str, help="Suffix used fo filter data")
parser.add_argument("--save_format", default="nii", type=str, help="Format of saved file")

## parse arguments
integrated_args = parser.parse_args()
integrated_args = parser_pack.ParserUse(integrated_args.cfg, log="test").add_args(integrated_args)

# trained model
integrated_args.gpu = str(integrated_args.gpu)


# integrated_args.resume = integrated_args.trained_model


# =========================================================
#  main program for prediction
# =========================================================
def main():
    setproctitle.setproctitle(integrated_args.cfg)
    os.environ["CUDA_VISIBLE_DEVICES"] = integrated_args.gpu
    assert torch.cuda.is_available(), "GPU is needed for prediction"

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
        # get membrane binary shell
        test_folder_attributes = dict(root=integrated_args.predict_data_path, is_nuc_labelled=True, is_mem_labelled=False)
        # nii.gz to pickle, make it easier to read in neural network
        data_pkl_loader(test_folder_attributes, embryo_names=integrated_args.predicting_embryos,
                        max_times=integrated_args.max_times)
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

        root_path = integrated_args.predict_data_path
        is_scoring = False

        # if integrated_args.get_memb_bin or integrated_args.get_cell:
        #     if integrated_args.test_embryos is None:
        #         integrated_args.test_embryos = [name for name in os.listdir(root_path) if os.path.isdir(os.path.join(root_path, name))]
        Dataset = getattr(datasets, integrated_args.dataset)
        test_set = Dataset(root=root_path, membrane_names=integrated_args.test_embryos, for_train=False,
                           transforms=integrated_args.test_transforms,
                           return_target=is_scoring, suffix=integrated_args.suffix, max_times=integrated_args.max_times)
        test_loader = DataLoader(
            dataset=test_set,
            batch_size=1,
            shuffle=False,
            # collate_fn=test_set.collate, # control how data is stacked
            num_workers=10,
            pin_memory=True
        )

        # =============================================================
        #  begin prediction
        # =============================================================
        #  Prepare (or clear) in order to update all files
        if integrated_args.get_memb_bin or integrated_args.get_cell:
            for embryo_name in integrated_args.test_embryos:
                if os.path.isdir(os.path.join("./output", embryo_name)):
                    shutil.rmtree(os.path.join("./output", embryo_name))
        logging.info("-" * 50)
        logging.info(msg)

        # the file will save in the segMemb folder
        with torch.no_grad():
            validate(
                valid_loader=test_loader,  # dataset loader
                model=model,  # model
                savepath="./output",  # output folder
                names=test_set.names,  # stack name lists
                scoring=False,  # whether keep accuracy
                save_format=".nii.gz",  # save volume format
                # snapsot=visualizer,  # whether keep snap
                postprocess=False,
                size=test_set.size
            )


if __name__ == "__main__":
    main()
