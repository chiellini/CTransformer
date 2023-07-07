# import other's package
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
from train_utils.validation_during_training import validation_in_training

cudnn.benchmark = True  # let auto-tuner find the most efficient network (used in fixed network.)

# set parameters
this_parameters = argparse.ArgumentParser()
this_parameters.add_argument('-cfg', '--cfg', default='TRAIN', required=True, type=str,
                             help='Your detailed configuration of the network')
this_parameters.add_argument('-gpu', '--gpu', default=[0,1], type=str,
                             help='support one GPU & multiple GPUs.')
# this_parameters.add_argument('-restore', '--restore', default='', type=str)
this_parameters.add_argument('--show_image_freq', default=20, type=int, help="frequency of showing MembAndNuc")
this_parameters.add_argument('--show_loss_freq', default=5, type=int, help="frequency of showing loss")

## parse arguments
this_args = this_parameters.parse_args()
integrated_args = parser_pack.ParserUse(this_args.cfg, log='train').add_args(this_args)
# integrated_args.gpu = list(integrated_args.gpu)

path_cpkts = integrated_args.makedir()
integrated_args.path_resume = os.path.join(path_cpkts, integrated_args.get('restore', ''))
print(integrated_args.path_resume)

if integrated_args.show_image_freq > 0 or integrated_args.show_loss_freq > 0:
    visualizer = Visualizer(1)


def main():
    """
    :return:
    """
    # print(type(integrated_args.gpu))
    # os.environ["CUDA_VISIBLE_DEVICES"] = integrated_args.gpu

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
        device = torch.device("cuda:"+str(integrated_args.gpu[0]) if torch.cuda.is_available() else "cpu")
        this_network = this_model.to(device)
    # this_network = torch.nn.DataParallel(this_model).cuda()  # instance
    # print(this_model, this_network)
    # make_dot(this_network,params=dict(this_model.named_parameters()))
    # todo : how to adjust?modify? Adam or SGD?
    this_optimizer = getattr(torch.optim, integrated_args.opt)(this_network.parameters(), **integrated_args.opt_params)
    this_criterion = getattr(criterions, integrated_args.criterion)

    # =====================================================
    #  resume network
    # =====================================================
    msg = ""  # msg to log
    if integrated_args.path_resume is not None:
        print(integrated_args.path_resume)
        if os.path.isfile(integrated_args.path_resume):
            print("==>Loading checking point {}".format(integrated_args.path_resume))
            checkpoint = torch.load(integrated_args.path_resume)
            integrated_args.start_iter = checkpoint["iter"]
            this_network.load_state_dict(checkpoint["state_dict"])
            this_optimizer.load_state_dict(checkpoint["optim_dict"])
            msg = "==>Finish loading checkpoint {}".format(integrated_args.path_resume)
        else:
            msg = "==>!!! Cannot find checkpoint at {}".format(integrated_args.path_resume)
    else:
        msg = "-" * 20 + "New training" + "-" * 20
    print(msg)
    # msg += "\n" + str(integrated_args)
    # logging.info(integrated_args)

    # =====================================================
    #  set dataset loader
    # =====================================================
    # get the dataset class name in ./data_utils/datasets.py in TRAIN.yaml
    dataset_class_name = getattr(datasets, integrated_args.dataset_name)
    # load the dataset with the dataset_name in datasets by ourselves
    # specify the transforms in datasets if integrated_args.train_transforms(TRAIN.yaml) is None
    train_set = dataset_class_name(root=integrated_args.train_data_dir,
                                   mem_edt_threshold=integrated_args.get('mem_edt_threshold', None),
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
    # ====================================================
    #  start training
    # ====================================================
    torch.set_grad_enabled(True)
    enum_batches = len(train_set) / float(integrated_args.batch_size)  # number of iteration in each epoch
    best_saved_model = None
    mean_square_log_error_loss, cosine_similarity_,best_memb_mse, best_memb_nll, best_memb_ce = 0, 0, 0,0,0
    for i, data in enumerate(train_loader, integrated_args.start_iter):
        #  record process
        elapsed_bsize = int(i / enum_batches) + 1
        epoch = int((i + 1) / enum_batches)
        setproctitle.setproctitle("Epoch: {}/{}".format(elapsed_bsize, integrated_args.num_epochs))  # set process name

        # =========================================
        #  adjust learning rate: hype parameters
        # =========================================
        adjust_learning_rate(this_optimizer, epoch, integrated_args.num_epochs, integrated_args.opt_params.lr)

        #  go through the network
        # print(len(data),data[0].shape,data[1].shape)
        # data = [t.cuda(non_blocking=True) for t in data]  # Set non_blocking for multiple GPUs
        # assert integrated_args.is_mem
        raw_mem_nuc_transformed, labeled_mem_nuc_gt = data[:2]
        labeled_mem_nuc_gt = labeled_mem_nuc_gt.to(device)
        # labeled_mem_nuc_gt
        # print('input of network raw data shape: ', raw_mem_nuc_transformed.shape, '<-> labelled data shape: ',
        #       labeled_mem_nuc_gt.shape)
        output_pred = this_network(raw_mem_nuc_transformed.to(device))

        # todo: rewrite the criterion method so that the loss function can be applied on multiple channel and batch
        print(output_pred.shape)
        if output_pred.shape[1] > 1:  # multiple channel output
            output_pred = output_pred[:, :1, :, :, :]

        if integrated_args.criterion_kwargs is not None:
            # vnet get 2 channel output, use the first channel!!!
            # todo: it looks like the criterion use here is not that reasonable and strange, why not use torchmetrics to rewrite them
            # todo: another problem, is it eclidean distance really useful? why regression if we just want to sematically segment the membrane as binary segmentation task?


            # print(torch.unique(output_pred,return_counts=True))
            loss = this_criterion(output_pred, labeled_mem_nuc_gt, **integrated_args.criterion_kwargs)
            weight_for_loss=(labeled_mem_nuc_gt!=0).sum()/(labeled_mem_nuc_gt==0).sum()
            print(loss,weight_for_loss)
            loss=loss*weight_for_loss
        else:
            raise Exception("Sorry, criterion must be specified in the yaml file")

        #  backward
        this_optimizer.zero_grad()
        loss.backward()
        this_optimizer.step()

        # =============================================================
        #   Show mmiddle results
        if integrated_args.show_image_freq > 0 and (i % integrated_args.show_image_freq) == 0:
            slice_num = raw_mem_nuc_transformed.shape[-1] // 2
            image_dict = dict(Raw1=raw_mem_nuc_transformed[0, 0, :, :, slice_num].float(),
                              Raw2=raw_mem_nuc_transformed[0, 1, :, :, slice_num].float(),
                              target_bin=labeled_mem_nuc_gt[0, 0, :, :, slice_num].float(),
                              output_bin=output_pred[0, 0, :, :, slice_num].float())

            visualizer.show_current_images(image_dict)

        if integrated_args.show_loss_freq > 0 and (i % integrated_args.show_loss_freq) == 0:
            # mean_square_log_error_loss = mean_squared_log_error(output_pred, labeled_mem_nuc_gt)*100

            # cosine_similarity_ = cosine_similarity(output_pred, labeled_mem_nuc_gt)

            visualizer.plot_current_losses(progress_ratio=(i + 1) / enum_batches,
                                           losses=dict(loss=loss.item()))
        # =============================================================

        #  ===============save trained model and test it if it is the best model==========

        if (i + 1) % int(enum_batches * integrated_args.valid_save_freq) == 0:
            file_name = os.path.join(path_cpkts, "model_epoch_{}.pth".format(epoch))
            torch.save(dict(
                iter=i,
                state_dict=this_network.state_dict(),
                optim_dict=this_optimizer.state_dict()
            ), file_name)
            # todo : calculate the iou for binary segmentation and dice score for cell instance segmentation
            memb_mse, memb_nll, memb_ce = validation_in_training(this_network, device, integrated_args)
            if best_saved_model is None:
                logging.info('best saved model changed from', best_saved_model, ' to ', file_name)
                logging.info('this loss: ', memb_mse, memb_nll, memb_ce)
                best_saved_model = file_name
                best_memb_mse = memb_mse
                best_memb_nll = memb_nll
                best_memb_ce = memb_ce
            else:
                print('currently best loss: ', best_memb_mse, best_memb_nll, best_memb_ce)
                print('this loss: ', memb_mse, memb_nll, memb_ce)
                if memb_mse < best_memb_mse:
                    print('best saved model changed from', best_saved_model, ' to ', file_name)
                    best_saved_model = file_name
                    best_memb_mse = memb_mse
                    best_memb_nll = memb_nll
                    best_memb_ce = memb_ce
        # logging.info("Iter {0:}, Epoch {1:.4f}, Loss {2:.7f}".format(i + 1, (
        #             i + 1) / enum_batches, loss.item()))

    # #  save the last model
    # i = num_iters + integrated_args.start_iter
    # file_name = os.path.join(path_cpkts, "model_last.pth")
    # torch.save(dict(
    #     iter=i,
    #     state_dict=this_network.state_dict(),
    #     optim_dict=this_optimizer.state_dict()
    # ), file_name)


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
