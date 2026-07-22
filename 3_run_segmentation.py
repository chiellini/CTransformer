#  import dependency library
import glob
import os
import argparse
import logging
import random
import shutil
import numpy as np
import torch
# import setproctitle
import torch.optim
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader

#  import user's library
import networks
from data_utils import datasets
import para_config.parser as parser_pack
from networks.network_utils import count_network_parameters
from segmentation_utils.prediction import testing_seg_memb, running_seg_memb
from segmentation_utils.instance_segmentation import validate_test_evaluate_membrane2cell

# validate the model on validation dataset

cudnn.benchmark = True  # https://zhuanlan.zhihu.com/p/73711222 to accelerate the network
path = os.path.dirname(__file__)

this_parameters = argparse.ArgumentParser()
this_parameters.add_argument('-cfg', '--cfg', default='PREDICTION', required=True, type=str,
                             help='Your detailed configuration of the network')
this_parameters.add_argument('-gpu', '--gpu', default=[0, 1], type=str,  # SHOULD BE THE SAME AS TRAINING
                             help='support one GPU & multiple GPUs.')
# this_parameters.add_argument('-restore', '--restore', default='', type=str)
this_parameters.add_argument('--show_image_freq', default=20, type=int, help="frequency of showing MembAndNuc")
this_parameters.add_argument('--show_loss_freq', default=5, type=int, help="frequency of showing loss")

## parse arguments
integrated_args = this_parameters.parse_args()
integrated_args = parser_pack.ParserUse(integrated_args.cfg, log="running_pseudo").add_args(integrated_args)
# Backward-compatible config aliases.
integrated_args.is_predict_memb = integrated_args.get(
    'is_predict_memb',
    integrated_args.get('is_predict_membrane', integrated_args.get('get_memb_bin', False))
)
integrated_args.is_segment_cell = integrated_args.get(
    'is_segment_cell',
    integrated_args.get('is_get_cell', integrated_args.get('get_cell', False))
)
integrated_args.workflow_step = integrated_args.get('workflow_step', '3_RUN')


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


def adapt_checkpoint_state_dict(state_dict, model_state_dict, input_channel_mode='raw_memb'):
    adapted_state_dict = {}
    adapted_input_keys = []
    skipped_keys = []

    valid_first_channel_modes = {'raw_memb', 'memb', 'membrane', 'segmemb', 'first'}
    valid_mean_modes = {'mean', 'avg', 'average'}
    input_channel_mode = str(input_channel_mode).lower()

    for key, value in state_dict.items():
        if key not in model_state_dict:
            skipped_keys.append((key, tuple(value.shape) if hasattr(value, 'shape') else None, 'missing in model'))
            continue

        target_value = model_state_dict[key]
        if target_value.shape == value.shape:
            adapted_state_dict[key] = value
            continue

        is_conv3d_weight = len(value.shape) == 5 and len(target_value.shape) == 5
        can_adapt_input_channels = (
            is_conv3d_weight
            and value.shape[0] == target_value.shape[0]
            and value.shape[2:] == target_value.shape[2:]
            and target_value.shape[1] == 1
            and value.shape[1] > 1
        )
        if can_adapt_input_channels:
            if input_channel_mode in valid_first_channel_modes:
                adapted_state_dict[key] = value[:, :1, ...]
            elif input_channel_mode in valid_mean_modes:
                adapted_state_dict[key] = value.mean(dim=1, keepdim=True)
            else:
                raise ValueError(
                    "Unsupported checkpoint_input_channel_mode `{}`. Use raw_memb or mean.".format(
                        input_channel_mode
                    )
                )
            adapted_input_keys.append((key, tuple(value.shape), tuple(target_value.shape)))
            continue

        skipped_keys.append((key, tuple(value.shape), tuple(target_value.shape)))

    return adapted_state_dict, adapted_input_keys, skipped_keys


# integrated_args.resume = integrated_args.trained_model


# ============================================================================================================
#  main program for prediction, run the segmentation and generate all membrane segmentation and cell instance
# ============================================================================================================
def main():
    gpu_ids = parse_gpu_ids(integrated_args.gpu)

    if integrated_args.is_predict_memb:
        # =====================================================
        #   set seed for randomization
        # =====================================================
        random.seed(integrated_args.seed)
        np.random.seed(integrated_args.seed)
        torch.manual_seed(integrated_args.seed)
        torch.cuda.manual_seed(integrated_args.seed)

        # ==============================================================
        # start to predict the inconstant eggshell (prediction, binary segmentation)
        # =============================================================

        # =====================================================
        #  construct network
        # =====================================================
        Network = getattr(networks, integrated_args.net)  # select the network
        this_model = Network(**integrated_args.net_params)
        if torch.cuda.device_count() > 1 and len(gpu_ids) > 1:
            print("Using", torch.cuda.device_count(), "GPUs!")
            # Set the device to the first GPU
            this_gpu_device = torch.device("cuda:{}".format(gpu_ids[0]))
            # Create a model and move it to the first GPU
            this_network = this_model.to(this_gpu_device)
            # Use DataParallel to wrap the model and use multiple GPUs
            this_network = torch.nn.DataParallel(this_network)
        else:
            print("Using only one GPU")
            this_gpu_device = torch.device(
                "cuda:" + str(gpu_ids[0]) if torch.cuda.is_available() else "cpu")
            this_network = this_model.to(this_gpu_device)
        # ===================================
        # load the trained model
        # ===================================
        print("=" * 20 + "Loading parameters {}".format(integrated_args.trained_model) + "=" * 20)
        assert os.path.isfile(integrated_args.trained_model), "{} ".format(
            integrated_args.trained_model) + "doesn't exist"
        try:
            check_point = torch.load(integrated_args.trained_model, map_location=this_gpu_device, weights_only=False)
        except TypeError as exc:
            if "weights_only" not in str(exc):
                raise
            check_point = torch.load(integrated_args.trained_model, map_location=this_gpu_device)
        integrated_args.start_iter = check_point.get("iter", 0)

        # 处理 DataParallel 保存的模型（移除 module. 前缀）
        state_dict = check_point["state_dict"]
        if any(k.startswith("module.") for k in state_dict.keys()):
            print("Detected DataParallel checkpoint, removing 'module.' prefix...")
            state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

        checkpoint_input_channel_mode = integrated_args.get('checkpoint_input_channel_mode', 'raw_memb')
        state_dict, adapted_input_keys, skipped_keys = adapt_checkpoint_state_dict(
            state_dict,
            this_network.state_dict(),
            input_channel_mode=checkpoint_input_channel_mode
        )
        if adapted_input_keys:
            print(
                "Adapted checkpoint input-channel weights with mode `{}`:".format(
                    checkpoint_input_channel_mode
                )
            )
            for key, source_shape, target_shape in adapted_input_keys:
                print("  {}: {} -> {}".format(key, source_shape, target_shape))
        if skipped_keys:
            print("Skipped checkpoint parameters with incompatible shapes:")
            for key, source_shape, target_shape in skipped_keys:
                print("  {}: {} -> {}".format(key, source_shape, target_shape))

        this_network.load_state_dict(state_dict, strict=False)
        msg = ("Loaded trained model {}".format(integrated_args.trained_model, integrated_args.start_iter))
        # model_parameters_num = count_network_parameters(this_network)
        # print(this_network.parameters())
        # msg = msg + "\n" + str(integrated_args) + '\n The number of the parameters of this network ' + str(
        #     model_parameters_num)
        # logging.info(msg)

        # =============================================================
        #    set data loader
        # =============================================================
        if not integrated_args.get('run_data_path', None):
            raise ValueError("Missing `run_data_path` in cfg for running inference.")
        if not integrated_args.get('output_data_path', None):
            raise ValueError("Missing `output_data_path` in cfg for running inference.")
        Dataset = getattr(datasets, integrated_args.dataset_name)
        dataset_kwargs = dict(
            embryo_names=integrated_args.running_embryo_names,
            root=integrated_args.run_data_path,
            is_input_nuc_channel=integrated_args.is_input_nuc_channel,
            transforms=integrated_args.run_transforms,
        )
        if integrated_args.get('run_timepoints', None) is not None:
            dataset_kwargs['timepoints'] = integrated_args.run_timepoints
        if integrated_args.get('run_timepoint_min', None) is not None:
            dataset_kwargs['timepoint_min'] = integrated_args.run_timepoint_min
        if integrated_args.get('run_timepoint_max', None) is not None:
            dataset_kwargs['timepoint_max'] = integrated_args.run_timepoint_max
        running_dataset = Dataset(**dataset_kwargs)
        running_loader = DataLoader(
            dataset=running_dataset,
            batch_size=1,
            shuffle=False,
            # collate_fn=test_set.collate, # control how data is stacked
            num_workers=0,  # Disable multiprocessing to avoid zlib errors
            pin_memory=True
        )
        # print('data testing generation ', running_dataset.get_embryo_names(), len(running_dataset))

        # =============================================================
        #  begin prediction
        # =============================================================
        #  Prepare (or clear) in order to update all files
        # saving_prediction_path = r'./DataSource/RunningDataset'
        logging.info("-" * 50)
        logging.info(msg)

        # the file will save in the segMemb folder
        with torch.no_grad():
            running_seg_memb(
                running_dataloader=running_loader,  # dataset loader
                model=this_network,  # model
                gpu_device=this_gpu_device,
                savepath=integrated_args.output_data_path,  # output folder
                embryo_names=running_dataset.get_embryo_names(),
                is_4D=integrated_args.get('is_4D', False),
                run_data_path=integrated_args.get('run_data_path', None),
                sr_z_downsample_factor=integrated_args.get('sr_z_downsample_factor', None),
                four_d_output_mode=integrated_args.get('four_d_output_mode', 'all')
                # snapsot=visualizer,  # whether keep snap
            )

    if integrated_args.is_segment_cell:

        # read the binary segmentation in segMemb folder and process them
        validate_test_evaluate_membrane2cell(integrated_args)


if __name__ == "__main__":
    main()
