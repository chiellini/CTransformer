# import other's package
import numpy as np
import argparse
import os
import random
import logging
import setproctitle
import torch.multiprocessing as mp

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
from data_utils.sampler import CycleSampler, RandomSampler
from data_utils.data_util_func import init_fn
# from train_utils.loss_func import calTopoLoss
from train_utils.criterions import mse_loss, generalized_dice_loss, torch_mse_log_loss
from train_utils.topological_func import multiple_process_4_calculate_ph_distance
from train_utils.validation_during_training import validate_memb_seg_assembly

cudnn.benchmark = True  # let auto-tuner find the most efficient network (used in fixed network.)

# set parameters
this_parameters = argparse.ArgumentParser()
this_parameters.add_argument('-cfg', '--cfg', default='TRAIN', required=True, type=str,
                             help='Your detailed configuration of the network')
this_parameters.add_argument('-gpu', '--gpu', default=[0, 1], type=str,
                             help='support one GPU & multiple GPUs.')
# this_parameters.add_argument('-restore', '--restore', default='', type=str)
this_parameters.add_argument('--show_image_freq', default=2, type=int, help="frequency of showing MembAndNuc")
this_parameters.add_argument('--show_loss_freq', default=2, type=int, help="frequency of showing loss")

## parse arguments
this_args = this_parameters.parse_args()
integrated_args = parser_pack.ParserUse(this_args.cfg, log='training_enhancement_topologically').add_args(this_args)
# integrated_args.gpu = list(integrated_args.gpu)

path_cpkts = integrated_args.makedir()
integrated_args.path_resume = os.path.join(path_cpkts, integrated_args.get('restore', ''))
print(integrated_args.path_resume)
# if integrated_args.batch_size > 2 and integrated_args.get('is_loss_use_topo', False):
#     torch.multiprocessing.set_start_method('spawn')

if integrated_args.show_image_freq > 0 or integrated_args.show_loss_freq > 0:
    visualizer = Visualizer(1)


# print("git远程修改 test1 by zhuzhen ")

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
    # =====================================================
    #   set seed for randomization
    # =====================================================
    random.seed(integrated_args.seed)
    np.random.seed(integrated_args.seed)
    torch.manual_seed(integrated_args.seed)
    torch.cuda.manual_seed(integrated_args.seed)

    # =====================================================
    #  construct network
    # =====================================================
    Network = getattr(networks, integrated_args.net)
    gpu_ids = parse_gpu_ids(integrated_args.gpu)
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
    this_optimizer = getattr(torch.optim, integrated_args.opt)(this_network.parameters(), **integrated_args.opt_params)

    # =====================================================
    #  resume network
    # =====================================================
    if integrated_args.path_resume is not None:
        logging.info(integrated_args.path_resume)
        if os.path.isfile(integrated_args.path_resume):
            logging.info("==>Loading checking point {}".format(integrated_args.path_resume))
            checkpoint = torch.load(integrated_args.path_resume)
            integrated_args.start_iter = checkpoint["iter"]
            this_network.load_state_dict(checkpoint["state_dict"])
            this_optimizer.load_state_dict(checkpoint["optim_dict"])
            msg = "==>Finish loading checkpoint {}".format(integrated_args.path_resume)
        else:
            msg = "==>No checkpoint at {} and training from random state".format(integrated_args.path_resume)
    else:
        msg = "-" * 20 + "New training" + "-" * 20
    logging.info(msg)
    # logging.info(integrated_args)

    # =====================================================
    #  set dataset loader
    # =====================================================
    # get the dataset class name in ./data_utils/datasets.py in TRAIN.yaml
    dataset_class_name = getattr(datasets, integrated_args.dataset_name)
    # load the dataset with the dataset_name in datasets by ourselves
    # specify the transforms in datasets if integrated_args.train_transforms(TRAIN.yaml) is None
    train_set = dataset_class_name(datasource_root=integrated_args.train_data_dir,
                                   seg_membrane_input_root=integrated_args.seg_membrane_input_root,
                                   is_input_nuc_channel=integrated_args.is_input_nuc_channel,
                                   # under training, membrane labelled is neccessary
                                   transforms=integrated_args.train_transforms)
    # print(train_set)
    # train_set = Dataset()
    # 54 * 50 // 2 =
    num_iters = integrated_args.num_iters or (len(train_set) * integrated_args.num_epochs) // integrated_args.batch_size
    print('total number iteration', num_iters, '; finished iteration number', integrated_args.start_iter,
          '; calculated by epochs x training image number / batch size')
    num_iters -= integrated_args.start_iter
    # how to iterazie the training data, random or follow order?
    train_sampler = CycleSampler(len(train_set), num_iters * integrated_args.batch_size)
    print('batch_size ::::', integrated_args.batch_size)

    # ====================================================
    #  start training
    # ====================================================
    # torch.set_grad_enabled(True)
    if integrated_args.get('is_loss_use_topo', False):
        torch.manual_seed(integrated_args.seed)
        mp.set_start_method('spawn', force=True)
        print('topologically, create {} torch processes'.format(integrated_args.num_processes))
        this_network.share_memory()
        processes=[]
        for process_rank in range(integrated_args.num_processes):
            # cell_number_this = cell_numbers[].sum() / len(cell_numbers)
            p = mp.Process(target=train_mp, args=(
                process_rank,
                train_set,
                train_sampler,
                this_network,
                this_optimizer,
                device,
                integrated_args
                )
            )
            p.start()
            processes.append(p)
        for p in processes:
            p.join()
    else:
        train_loader = DataLoader(
            dataset=train_set,
            batch_size=integrated_args.batch_size,
            # collate_fn=train_set.collate,
            sampler=train_sampler,
            num_workers=integrated_args.workers,
            pin_memory=True,
            worker_init_fn=init_fn
        )
        print('currently train loader length: ', len(train_loader))
        enum_batches = len(train_set) / float(integrated_args.batch_size)  # number of iteration in each epoch
        for i, data in enumerate(train_loader, integrated_args.start_iter):
            #  record process
            elapsed_bsize = int(i / enum_batches) + 1
            epoch = int((i + 1) / enum_batches)

            # set process name for better tracing in the system
            setproctitle.setproctitle("Epoch: {}/{}".format(elapsed_bsize, integrated_args.num_epochs))

            # =========================================
            #  adjust learning rate: hype parameters
            # =========================================
            adjust_learning_rate(this_optimizer, epoch, integrated_args.num_epochs, integrated_args.opt_params.lr)

            #  go through the network

            raw_mem_nuc_transformed, labeled_mem_nuc_gt, _,gt_persistent_diagram_paths, cell_numbers = data
            labeled_mem_nuc_gt = labeled_mem_nuc_gt.to(device)

            # gt_persistent_diagram = gt_persistent_diagram.to(device)
            # labeled_mem_nuc_gt
            print('input of network raw data shape: ', raw_mem_nuc_transformed.shape, '<-> labelled data edt shape: ',
                  labeled_mem_nuc_gt.shape, 'persistent diagram path: ',
                  gt_persistent_diagram_paths)
            output_pred = this_network(raw_mem_nuc_transformed.to(device))

            # todo: rewrite the criterion method so that the loss function can be applied on multiple channel and batch
            # print(output_pred.shape)
            assert output_pred.shape[1] == 1
            assert labeled_mem_nuc_gt.shape[1] == 1

            mean_square_log_error_loss = torch_mse_log_loss(output_pred, labeled_mem_nuc_gt)
            # weight_for_loss = (raw_mem_nuc_transformed != 0).sum() / (raw_mem_nuc_transformed == 0).sum().to(device)

            cell_number_this = cell_numbers.sum() / len(cell_numbers)
            weight_for_loss = (torch.tensor(cell_number_this) / 100).to(device)
            # print(weight_for_loss)

            if integrated_args.get('is_loss_use_topo', False):

                pd_loss = 0.005 * torch.mean(torch.from_numpy(np.array(
                    multiple_process_4_calculate_ph_distance(output_pred, gt_persistent_diagram_paths,
                                                             integrated_args.batch_size)))).to(device)
                loss = weight_for_loss * (pd_loss + mean_square_log_error_loss)
                print(mean_square_log_error_loss, pd_loss)
            else:
                loss = weight_for_loss * mean_square_log_error_loss
                print(mean_square_log_error_loss)
            #  backward
            this_optimizer.zero_grad()
            loss.backward()
            this_optimizer.step()

            # =============================================================
            #   Show middle results
            if integrated_args.show_image_freq > 0 and (i % integrated_args.show_image_freq) == 0:
                slice_num = raw_mem_nuc_transformed.shape[-1] // 2
                image_dict = dict(Raw1=raw_mem_nuc_transformed[0, 0, :, :, slice_num].float(),
                                  Raw2=raw_mem_nuc_transformed[0, 1, :, :, slice_num].float(),
                                  target=labeled_mem_nuc_gt[0, 0, :, :, slice_num].float(),
                                  output_bin=output_pred[0, 0, :, :, slice_num].float())

                visualizer.show_current_images(image_dict)

            if integrated_args.show_loss_freq > 0 and (i % integrated_args.show_loss_freq) == 0:
                # cosine_similarity_ = cosine_similarity(output_pred, labeled_mem_nuc_gt)
                logging.info("Iter {0:}, Epoch {1:.4f}, Loss {2:.7f}".format(i + 1, (
                        i + 1) / enum_batches, loss.item()))
                visualizer.plot_current_losses(progress_ratio=(i + 1) / enum_batches,
                                               losses=dict(loss=loss.item()))
            # =============================================================

            #  ===============save trained model and test it if it is the best model==========

            if (i + 1) % int(enum_batches * integrated_args.save_freq) == 0:
                file_name = os.path.join(path_cpkts, "model_epoch_{}.pth".format(epoch))
                torch.save(dict(
                    iter=i,
                    state_dict=this_network.state_dict(),
                    optim_dict=this_optimizer.state_dict()
                ), file_name)

        #  save the last model
        i = num_iters + integrated_args.start_iter
        file_name = os.path.join(path_cpkts, "model_last.pth")
        torch.save(dict(
            iter=i,
            state_dict=this_network.state_dict(),
            optim_dict=this_optimizer.state_dict()
        ), file_name)


def adjust_learning_rate(optimizer, epoch, MAX_EPOCHES, INIT_LR, power=0.9):  # find some training tricks
    for param_group in optimizer.param_groups:
        random_coefficient = random.randint(0, 99)
        fluctuation_coefficient = 10
        if random_coefficient < 99:
            param_group['lr'] = round(INIT_LR * np.power(1 - (epoch) / MAX_EPOCHES, power), 8)
        else:
            param_group['lr'] = round(fluctuation_coefficient * INIT_LR * np.power(1 - (epoch) / MAX_EPOCHES, power), 8)




if __name__ == "__main__":
    main()
