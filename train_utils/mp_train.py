import os

import setproctitle
import torch
from torch.utils.data import DataLoader

from data_utils.data_util_func import init_fn


def train_mp(process_rank,train_set,train_sampler,model, optimizer,device,integrated_args):
    torch.manual_seed(integrated_args.seed+process_rank)
    model.eval()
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
        pid = os.getpid()
        setproctitle.setproctitle("{}/{}_epoch_{}".format(elapsed_bsize, integrated_args.num_epochs,str(pid)))
        adjust_learning_rate(optimizer, epoch, integrated_args.num_epochs, integrated_args.opt_params.lr)
        raw_mem_nuc_transformed, labeled_mem_nuc_gt, _, gt_persistent_diagram_paths, cell_numbers = data
        labeled_mem_nuc_gt = labeled_mem_nuc_gt.to(device)

        # gt_persistent_diagram = gt_persistent_diagram.to(device)
        # labeled_mem_nuc_gt
        print('input of network raw data shape: ', raw_mem_nuc_transformed.shape, '<-> labelled data edt shape: ',
              labeled_mem_nuc_gt.shape, 'persistent diagram path: ',
              gt_persistent_diagram_paths)
        output_pred = model(raw_mem_nuc_transformed.to(device))

        # todo: rewrite the criterion method so that the loss function can be applied on multiple channel and batch
        # print(output_pred.shape)
        assert output_pred.shape[1] == 1
        assert labeled_mem_nuc_gt.shape[1] == 1

        mean_square_log_error_loss = torch_mse_log_loss(output_pred, labeled_mem_nuc_gt)
        # weight_for_loss = (raw_mem_nuc_transformed != 0).sum() / (raw_mem_nuc_transformed == 0).sum().to(device)

        cell_number_this = cell_numbers.sum() / len(cell_numbers)
        weight_for_loss = (torch.tensor(cell_number_this) / 100).to(device)
        pd_loss = 0.005 * torch.mean(torch.from_numpy(np.array(
            multiple_process_calculate_wassertein_distance(output_pred, gt_persistent_diagram_paths,
                                                           integrated_args.batch_size)))).to(device)
        loss = weight_for_loss * (pd_loss + mean_square_log_error_loss)
        print(mean_square_log_error_loss, pd_loss)

        #  backward
        model.train()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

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
            file_name = os.path.join(path_cpkts, "model_epoch_{},{}.pth".format(str(process_rank),epoch))
            torch.save(dict(
                iter=i,
                state_dict=model.state_dict(),
                optim_dict=optimizer.state_dict()
            ), file_name)
def adjust_learning_rate(optimizer, epoch, MAX_EPOCHES, INIT_LR, power=0.9):  # find some training tricks
    for param_group in optimizer.param_groups:
        random_coefficient = random.randint(0, 99)
        fluctuation_coefficient = 10
        if random_coefficient < 99:
            param_group['lr'] = round(INIT_LR * np.power(1 - (epoch) / MAX_EPOCHES, power), 8)
        else:
            param_group['lr'] = round(fluctuation_coefficient * INIT_LR * np.power(1 - (epoch) / MAX_EPOCHES, power), 8)

