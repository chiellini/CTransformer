'''testing trained model'''
import logging
#  import dependency library
import os
import time
import numpy as np
from tqdm import tqdm
from skimage.transform import resize
from tiler import Tiler, Merger
from torch import tensor
import torch.nn

# from torchmetrics import MeanSquaredLogError
from torchmetrics.functional import dice, mean_squared_log_error
from torchmetrics.functional.image import peak_signal_noise_ratio
from gtda.homology import CubicalPersistence

# from data_utils.augmentations import contour_distance
#  import user defined library
from .ProcessLib import delete_isolate_labels
from utils.data_io import nib_save, nib_load
from train_utils.criterions import VNet_soft_dice_score_loss


def testing_multiple_tiler_seg_memb(test_dataloader, model, output_size, savepath, embryo_names, tiler_shape,
                                    tiler_overlap):
    model.eval()  # make sure the model is not training
    runtimes = []
    for valida_data_idx, data in enumerate(tqdm(test_dataloader, desc="Generating binary or distance membrane:")):
        # if valida_data_idx == 0:
        #     print('go through first to avoid model failure')
        #     _ = model(data[0])

        print(embryo_names[valida_data_idx], 'input data shape', len(data), data[0].shape)
        # print(np.unique(data[0],return_counts=True))
        assert data[0].shape[0] == 1  # 'test batch must be 1'
        #
        #  go through the network
        pred_bin_save = None
        # ----tile the test images----
        if tiler_shape is not None and tiler_overlap is not None:
            raw_3d_image_list = []
            tiler_list = []
            padded_volume_list = []
            data_cpu = data[0].cpu().numpy()
            start_time = time.time()

            for channel_i in range(data_cpu.shape[1]):
                raw_3d_image_list.append(data_cpu[0, channel_i, :, :, :].copy())
                tiler_list.append(Tiler(
                    data_shape=raw_3d_image_list[channel_i].shape,
                    tile_shape=tiler_shape,  # (128, 128, 128),
                    overlap=tiler_overlap,  # (32, 32, 32),
                ))
            new_shape, padding = tiler_list[0].calculate_padding()
            for channel_i in range(data_cpu.shape[1]):
                tiler_list[channel_i].recalculate(data_shape=new_shape)
                padded_volume_list.append(np.pad(raw_3d_image_list[channel_i], padding, mode="reflect"))
            merger = Merger(tiler=tiler_list[0], window="overlap-tile")

            # Apply the processing function to each tile and add it to the merger
            for tile_id, tile in tiler_list[0](padded_volume_list[0], progress_bar=True):
                # go through the network to get result
                arr_data_block_list = []
                for tiler_idx, tiler in enumerate(tiler_list):
                    arr_data_block_list.append(tiler.get_tile(padded_volume_list[tiler_idx], tile_id))
                # from 3 dimension numpy list to 5 dimension tensor
                stacked_arr = tensor(np.expand_dims(np.stack(arr_data_block_list), axis=0))
                # print(stacked_arr.shape)
                pred_bin_block = model(stacked_arr)
                assert pred_bin_block.shape[0] == 1 and pred_bin_block.shape[1] == 1
                # print('predition data shape ', pred_bin_block.shape)

                merger.add(tile_id, (pred_bin_block[0, 0, :, :, :].cpu().numpy() * 256).astype(np.uint8))
            final_merged_pred_bin = merger.merge(extra_padding=padding)

            elapsed_time = time.time() - start_time
            runtimes.append(elapsed_time)
            print('final_merged_pred_bin shape', final_merged_pred_bin.shape)

            pred_bin_save = final_merged_pred_bin.transpose([1, 2, 0])

        else:
            # current only one channel in result is supported
            #  Regression only has one channel
            # assert final_merged_pred_bin.shape[1] == 1
            print('passing network on seg membrane for',
                  embryo_names[valida_data_idx].split("_")[0] + '_' + embryo_names[valida_data_idx].split("_")[1])
            start_time = time.time()
            # print(data)
            # x=data[0].clone()
            # test0=np.unique(x,return_counts=True)

            pred_bin = model(data[0])
            elapsed_time = time.time() - start_time
            runtimes.append(elapsed_time)
            #  Regression only has one channel
            if pred_bin.shape[1] > 1:
                pred_bin = delete_isolate_labels(pred_bin)
                pred_bin = pred_bin.argmax(1)  # [channel, height, width, depth]
            print('model output size:', pred_bin.shape)

            #  binary prediction
            pred_bin = pred_bin.cpu().numpy()
            pred_bin = pred_bin.squeeze().transpose([1, 2, 0])
            # test1=np.unique(pred_bin,return_counts=True)
            # print(np.unique(pred_bin,return_counts=True))
            pred_bin = resize(pred_bin, output_size, mode='constant', cval=0, order=0, anti_aliasing=False)
            pred_bin_save = (pred_bin * 256).astype(np.uint8)
            print('seg memb output size:', pred_bin_save.shape)

            #  binary prediction
            # =============for regression to save as binary segmentation only======================
            # prob_threshold = 0.9
            # pred_bin[pred_bin > prob_threshold] = 1
            # pred_bin[pred_bin < prob_threshold] = 0
            # ==========================================================vnet_softmax_dice_score==============================
        save_path = os.path.join(savepath, embryo_names[valida_data_idx].split("_")[0], 'SegMemb',
                                 embryo_names[valida_data_idx].split("_")[0] + '_' +
                                 embryo_names[valida_data_idx].split("_")[
                                     1] + "_segMemb.nii.gz")
        print(save_path)
        nib_save(pred_bin_save, save_path)

def running_seg_memb(
        running_dataloader,
        model,
        gpu_device,
        savepath,
        embryo_names,
        is_4D,
        run_data_path=None,
        sr_z_downsample_factor=None,
        four_d_output_mode='all'):
    model.eval()
    runtimes = []
    skipped_count = 0

    four_d_output_mode = str(four_d_output_mode).lower()
    if four_d_output_mode not in {'all', 'center'}:
        raise ValueError("four_d_output_mode must be either `all` or `center`")

    run_data_path_str = os.fspath(run_data_path) if isinstance(run_data_path, (str, os.PathLike)) else ""
    is_sr_run = "SREmbryos" in run_data_path_str
    if sr_z_downsample_factor is None:
        sr_z_downsample_factor = 4.0 if is_sr_run else 1.0
    try:
        sr_z_downsample_factor = float(sr_z_downsample_factor)
    except (TypeError, ValueError):
        sr_z_downsample_factor = 4.0 if is_sr_run else 1.0

    def _flatten_shape_values(shape_obj):
        values = []
        if isinstance(shape_obj, (tuple, list)):
            for v in shape_obj:
                if torch.is_tensor(v):
                    values.extend(v.detach().cpu().reshape(-1).tolist())
                elif isinstance(v, np.ndarray):
                    values.extend(v.reshape(-1).tolist())
                elif isinstance(v, (tuple, list)):
                    values.extend(np.array(v).reshape(-1).tolist())
                else:
                    values.append(v)
        elif torch.is_tensor(shape_obj):
            values.extend(shape_obj.detach().cpu().reshape(-1).tolist())
        elif isinstance(shape_obj, np.ndarray):
            values.extend(shape_obj.reshape(-1).tolist())
        else:
            values.append(shape_obj)
        return values

    def _normalize_shape(shape_obj):
        vals = _flatten_shape_values(shape_obj)
        if len(vals) < 3:
            raise ValueError(f"Invalid raw image shape object: {shape_obj}")
        return int(vals[0]), int(vals[1]), int(vals[2])

    def _get_save_shape(raw_shape):
        # For SR inputs, keep x/y and downsample z (e.g. 672 -> 168 when factor=4).
        if is_sr_run and sr_z_downsample_factor > 1:
            target_z = max(1, int(round(raw_shape[2] / sr_z_downsample_factor)))
            return int(raw_shape[0]), int(raw_shape[1]), target_z
        return int(raw_shape[0]), int(raw_shape[1]), int(raw_shape[2])

    if is_sr_run and sr_z_downsample_factor > 1:
        print(f"SR run detected: SegMemb z downsample factor = {sr_z_downsample_factor:g}")

    for i, data in enumerate(tqdm(running_dataloader, desc="Getting cell membrane prediction:")):
        raw_memb = data[0]
        raw_image_shape = data[1]
        raw_image_shape_normal = _normalize_shape(raw_image_shape)

        # Check if this is a placeholder from a failed file load
        if all(v == 0 for v in raw_image_shape_normal):  # Dummy data marker
            print(f"\n⚠ Skipping corrupted sample at index {i}")
            skipped_count += 1
            continue
        save_image_shape = _get_save_shape(raw_image_shape_normal)
        if i == 0 and save_image_shape != raw_image_shape_normal:
            print(f"SegMemb save shape: raw {raw_image_shape_normal} -> save {save_image_shape}")
        # middle_path_name = data[2]
        #  go through the network
        start_time = time.time()
        pred_bins = model(raw_memb.to(gpu_device))
        # print(pred_bins)
        pred_memb = pred_bins[0] if len(pred_bins) > 1 else pred_bins
        elapsed_time = time.time() - start_time
        runtimes.append(elapsed_time)
        #  Regression only has one channel
        # if pred_bin.shape[1] > 1:
        #     pred_bin = delete_isolate_labels(pred_bin)
        #     pred_bin = pred_bin.argmax(1)  # [channel, height, width, depth]

        #  probability map prediction
        if not is_4D:
            pred_memb = pred_memb[0, 0, :, :, :]
            # print(torch.unique(pred_memb))

            pred_memb_resized = pred_memb.cpu().numpy().transpose([1, 2, 0])
            # print(np.unique(pred_memb_resized))
            pred_memb_resized = resize(pred_memb_resized.astype(np.float32), save_image_shape, mode='constant',
                                                  cval=0, order=1,
                                                  anti_aliasing=True)

            #  binary prediction
            # =============for regression to save as binary segmentation only======================
            # prob_threshold = 0.8
            # pred_bin[pred_bin > prob_threshold] = 1
            # pred_bin[pred_bin < prob_threshold] = 0
            # embryo_name, tp = embryo_names[i].split('_')[:2]
            # save_path = os.path.join(savepath, embryo_name + '_' + tp + "_segMemb.nii.gz")
            # nib_save(pred_bin.astype(np.uint8), save_path)
            # ========================================================================================

            # distance map prediction
            # ==========================================================================
            embryo_name, tp = embryo_names[i].split('_')[:2]
            save_path = os.path.join(savepath, embryo_name,'SegMemb',embryo_name + '_' + tp + "_segMemb.nii.gz")
            # print('saving ', save_path)
            # print(np.unique(pred_memb_resized))
            nib_save((pred_memb_resized * 256).astype(np.int16), save_path)

            # nib_save((pred_memb_resized * 256).astype(np.uint8), save_path)
            # ===================================================================
        else:
            embryo_name, tp = embryo_names[i].split('_')[:2]
            tp_this=int(tp)
            interval_4d = 1
            number_4d = 1

            # raw_memb_4d_list_tem = []
            output_timepoints = list(range(
                tp_this - number_4d * interval_4d,
                tp_this + number_4d * interval_4d + 1,
                interval_4d,
            ))
            if four_d_output_mode == 'center':
                outputs_to_save = [(number_4d, tp_this)]
            else:
                outputs_to_save = list(enumerate(output_timepoints))

            for output_index, tp_4d_tem in outputs_to_save:
                pred_memb_this = pred_memb[0, output_index, :, :, :]
                # print(torch.unique(pred_memb_this))

                pred_memb_resized = pred_memb_this.cpu().numpy().transpose([1, 2, 0])
                # print(np.unique(pred_memb_resized))
                pred_memb_resized = resize(pred_memb_resized.astype(np.float32), save_image_shape, mode='constant',
                                           cval=0, order=1,
                                           anti_aliasing=True)
                if four_d_output_mode == 'center':
                    output_name = embryo_name + '_' + str(tp_4d_tem).zfill(3) + "_segMemb.nii.gz"
                else:
                    output_name = embryo_name + '_' + str(tp_4d_tem).zfill(3) + '_' + tp + "_segMemb.nii.gz"
                save_path = os.path.join(savepath, embryo_name, 'SegMemb', output_name)
                # print('saving ', save_path)
                # print(np.unique(pred_memb_resized))
                nib_save((pred_memb_resized * 256).astype(np.int16), save_path)

    print(f"\n" + "="*60)
    if skipped_count > 0:
        print(f"⚠ Prediction complete: {skipped_count} files skipped due to errors")
    else:
        print("✓ Prediction complete: all files processed successfully")
    print("="*60)


def testing_seg_memb(testing_dataloader, model, gpu_device, savepath, embryo_names):
    model.eval()
    runtimes = []

    for i, data in enumerate(tqdm(testing_dataloader, desc="Getting cell membrane prediction:")):
        # print('validating dataloader transformed data shape',data[0].shape)
        # x_raw_image, seg_edt_memb,raw_shape
        raw_memb = data[0]
        raw_image_shape = data[1]
        middle_path_name = data[2]
        #  go through the network
        start_time = time.time()
        pred_bins = model(raw_memb.to(gpu_device))
        # print(pred_bins)
        pred_memb = pred_bins[0] if len(pred_bins) > 1 else pred_bins
        elapsed_time = time.time() - start_time
        runtimes.append(elapsed_time)
        #  Regression only has one channel
        # if pred_bin.shape[1] > 1:
        #     pred_bin = delete_isolate_labels(pred_bin)
        #     pred_bin = pred_bin.argmax(1)  # [channel, height, width, depth]

        #  binary prediction
        pred_memb = pred_memb[0, 0, :, :, :]
        pred_memb_resized = pred_memb.cpu().numpy().transpose([1, 2, 0])
        pred_memb_resized = resize(pred_memb_resized.astype(float), raw_image_shape, mode='constant', cval=0, order=0,
                                   anti_aliasing=False)

        #  binary prediction
        # =============for regression to save as binary segmentation only======================
        # prob_threshold = 0.8
        # pred_bin[pred_bin > prob_threshold] = 1
        # pred_bin[pred_bin < prob_threshold] = 0
        # embryo_name, tp = embryo_names[i].split('_')[:2]
        # save_path = os.path.join(savepath, embryo_name + '_' + tp + "_segMemb.nii.gz")
        # nib_save(pred_bin.astype(np.uint8), save_path)
        # ========================================================================================

        # distance map prediction
        # ==========================================================================
        embryo_name, tp = embryo_names[i].split('_')[:2]
        save_path = os.path.join(savepath, middle_path_name[0], embryo_name + '_' + tp + "_segMemb.nii.gz")
        print('saving ', save_path)

        nib_save((pred_memb_resized * 256).astype(np.uint8), save_path)
        # ===================================================================


def validating_seg_memb(validation_dataloader, model, gpu_device, savepath, embryo_names, validation_dataset_root,
                        is_nuc_labelled,memb_edt_threshold,is_topo_validating=False,topo_threshold=0.8):
    model.eval()
    runtimes = []
    mean_square_error_list = []
    appedning_error_list = []
    vnet_dice_score_list = []
    detail_error_dict = {}
    for i, data in enumerate(tqdm(validation_dataloader, desc="Getting cell membrane prediction:")):
        # print('validating dataloader transformed data shape',data[0].shape)
        # x_raw_image, seg_edt_memb,raw_shape
        # print(data)
        raw_memb = data[0]
        gt_memb = data[1].to(gpu_device)
        raw_image_shape = data[2]
        raw_image_shape = np.array((raw_image_shape[0][0], raw_image_shape[1][0], raw_image_shape[2][0]))

        embryo_name, time_point = embryo_names[i].split('_')[:2]
        this_file_save_path = os.path.join(savepath, embryo_name + '_' + time_point + "_segMemb.nii.gz")
        this_file_save_topo_path = os.path.join(savepath, embryo_name + '_' + time_point + "_segMemb_topo.nii.gz")

        if os.path.exists(this_file_save_path) and is_topo_validating:
            pred_memb_tem=(nib_load(this_file_save_path).astype(float)/256).transpose([2, 0, 1])

            pred_memb=torch.as_tensor(pred_memb_tem,device=gpu_device)
        else:

            #  go through the network
            start_time = time.time()
            pred_bins = model(raw_memb.to(gpu_device))
            # print(pred_bins)
            pred_memb = pred_bins[0] if len(pred_bins) > 1 else pred_bins
            elapsed_time = time.time() - start_time
            runtimes.append(elapsed_time)
            #  Regression only has one channel
            # if pred_bin.shape[1] > 1:
            #     pred_bin = delete_isolate_labels(pred_bin)
            #     pred_bin = pred_bin.argmax(1)  # [channel, height, width, depth]

            pred_memb = pred_memb[0, 0, :, :, :]
            #

            if not is_nuc_labelled and len(torch.unique(gt_memb))==2 and memb_edt_threshold is None and not is_topo_validating:
                # print(max(pred_memb),min(pred_memb),torch.mean(pred_memb))
                pred_memb_tem = np.zeros(pred_memb.shape)
                pred_memb_tem[pred_memb.cpu().numpy() > 0.3] = 1
                # pred_memb_tem = contour_distance(pred_memb_tem, d_threshold=9)
                pred_memb=torch.tensor(pred_memb_tem).to(gpu_device)


        #  binary prediction
        # =============for regression to save as binary segmentation only======================
        # prob_threshold = 0.8
        # pred_bin[pred_bin > prob_threshold] = 1
        # pred_bin[pred_bin < prob_threshold] = 0
        # embryo_name, tp = embryo_names[i].split('_')[:2]
        # save_path = os.path.join(savepath, embryo_name + '_' + tp + "_segMemb.nii.gz")
        # nib_save(pred_bin.astype(np.uint8), save_path)
        # ========================================================================================

        # =========comparing the segmented cell membrane with the gt cell membrane labels===========

        # get the cell number
        segNuc_file = os.path.join(validation_dataset_root, "SegNuc", embryo_name + '_' + time_point + "_segNuc.nii.gz")
        nucleus_number_cell = len(np.unique(nib_load(segNuc_file))) - 1

        # start evaluate the pred and gt
        gt_memb = gt_memb[0, 0, :, :, :]
        # print(pred_memb.shape,gt_memb.shape,torch.unique(pred_memb),torch.unique(gt_memb))


        if not is_topo_validating:
            mean_square_error_loss = mean_squared_log_error(pred_memb, gt_memb)
            mean_square_error_list.append(mean_square_error_loss * nucleus_number_cell)

            error_ = peak_signal_noise_ratio(pred_memb, gt_memb)
            appedning_error_list.append(error_ * nucleus_number_cell)  # bigger is better
        else:
            # print(torch.max(pred_memb))
            pred_memb_volume_cpu = pred_memb.cpu().numpy().transpose([1, 2, 0])
            pred_memb_resized_volume_cpu = resize(pred_memb_volume_cpu.astype(np.float32), raw_image_shape, mode='constant', cval=0, order=1,
                                       anti_aliasing=True)

            threshold_0_semi_surpervised=topo_threshold
            step_interval_probability=0.05
            norm_pred_edt = np.full(pred_memb_resized_volume_cpu.shape, 9)
            # threshold_0_semi_surpervised=0.95 # find the best threshold from 0.95-0.85, interval 0.01
            # norm_pre
            norm_pred_edt[pred_memb_resized_volume_cpu > (threshold_0_semi_surpervised - step_interval_probability*9) ] = 9
            norm_pred_edt[pred_memb_resized_volume_cpu > (threshold_0_semi_surpervised - step_interval_probability*8) ] = 8
            norm_pred_edt[pred_memb_resized_volume_cpu > (threshold_0_semi_surpervised - step_interval_probability*7) ] = 7
            norm_pred_edt[pred_memb_resized_volume_cpu > (threshold_0_semi_surpervised - step_interval_probability*6) ] = 6
            norm_pred_edt[pred_memb_resized_volume_cpu > (threshold_0_semi_surpervised - step_interval_probability*5) ] = 5
            norm_pred_edt[pred_memb_resized_volume_cpu > (threshold_0_semi_surpervised - step_interval_probability*4) ] = 4
            norm_pred_edt[pred_memb_resized_volume_cpu > (threshold_0_semi_surpervised - step_interval_probability*3)] = 3
            norm_pred_edt[pred_memb_resized_volume_cpu > (threshold_0_semi_surpervised - step_interval_probability*2)] = 2
            norm_pred_edt[pred_memb_resized_volume_cpu > (threshold_0_semi_surpervised - step_interval_probability*1)] = 1
            norm_pred_edt[pred_memb_resized_volume_cpu > threshold_0_semi_surpervised ] = 0

            # ========================================================
            assert norm_pred_edt is not None
            norm_pred_edt_float=np.abs(-(norm_pred_edt.astype(np.float32)-9.0)/9.0)
            nib_save(norm_pred_edt_float, this_file_save_topo_path)

            torch_norm_edt=torch.as_tensor(norm_pred_edt_float.transpose([2, 0, 1]),device=gpu_device)
            mean_square_error_loss = mean_squared_log_error(torch_norm_edt, gt_memb)
            mean_square_error_list.append(mean_square_error_loss * nucleus_number_cell)
            #=========================================================
            # calculate the distance from backgroud to labelmembrane

            volume_filtration = norm_pred_edt[np.newaxis, ...]
            cubical_persistence = CubicalPersistence((0, 1, 2))
            volume_cubical = cubical_persistence.fit_transform(volume_filtration)
            # cubical_persistence.plot(volume_cubical)
            # print(volume_cubical)
            volume_h_arr = volume_cubical[0, :, 2].astype(int)
            v_h0_num, v_h1_num, v_h2_num = np.unique(volume_h_arr, return_counts=True)[1]

            pred_h2_pd = volume_cubical[0, v_h0_num + v_h1_num:, :]
            # print(pred_h2_pd.shape)

            # print(v_h2_num)
            pred_h2_pd = pred_h2_pd[(pred_h2_pd[:, 1] - pred_h2_pd[:, 0]) > 1, :]
            # cubical_persistence.plot(pred_h2_pd[np.newaxis,...])
            logging.info('membrane threshold number===>'+str(threshold_0_semi_surpervised))
            logging.info('total topological components of the persistent homology '+str(volume_cubical.shape))
            logging.info('the living time larger than 1, 2-dimensional hole in 3D Number '+ str(pred_h2_pd.shape))
            logging.info('nuclei number is here: '+str(nucleus_number_cell))
            error_=abs(nucleus_number_cell-pred_h2_pd.shape[0])
            logging.info('2-dimensional hole difference: '+str(error_))
            appedning_error_list.append(error_)

        vnet_softmax_dice_score_loss = VNet_soft_dice_score_loss(pred_memb, gt_memb)
        vnet_dice_score_list.append(vnet_softmax_dice_score_loss * nucleus_number_cell)  # less is better

        # ==========================================================================
        # if not os.path.exists(this_file_save_path) or not is_topo_validating:
        pred_memb = pred_memb.cpu().numpy().transpose([1, 2, 0])
        pred_memb_resized = resize(pred_memb.astype(np.float32), raw_image_shape, mode='constant', cval=0, order=1,
                                   anti_aliasing=True)
        if not is_nuc_labelled and len(torch.unique(gt_memb))==2 and memb_edt_threshold is None and not is_topo_validating:
            pred_memb_resized_tem=np.zeros(pred_memb_resized.shape)
            pred_memb_resized_tem[pred_memb_resized>0.3]=1
            nib_save((pred_memb_resized_tem).astype(np.int16), this_file_save_path)
        elif not is_topo_validating:
            nib_save((pred_memb_resized * 256).astype(np.int16), this_file_save_path)
        # ====================================================================

        detail_error_dict[embryo_name + '_' + str(time_point).zfill(3)] = [mean_square_error_loss, error_,
                                                                           vnet_softmax_dice_score_loss]

    # todo: output csv/excel
    mean_square_error_valid = sum(mean_square_error_list) / len(mean_square_error_list)
    psnr_valid = sum(appedning_error_list) / len(appedning_error_list)
    vnet_dice_score_valid = sum(vnet_dice_score_list) / len(vnet_dice_score_list)

    model.train()

    return mean_square_error_valid, psnr_valid, vnet_dice_score_valid, detail_error_dict

    # validation_seg_memb_file_paths=glob.glob(os.path.join(saving_prediction_path,'*segMemb.nii.gz'))
    # todo : calculate the tological loss
