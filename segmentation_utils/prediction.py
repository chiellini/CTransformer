'''testing trained model'''
#  import dependency library
import os
import time
import numpy as np
from tqdm import tqdm
from skimage.transform import resize
from tiler import Tiler, Merger
from torch import tensor

#  import user defined library
from .ProcessLib import delete_isolate_labels
from utils.data_io import nib_save


def validate_generating_seg_memb(valid_dataset, model, output_size, savepath, embryo_names, tiler_shape, tiler_overlap):
    model.eval()  # grantee the model is not training
    runtimes = []
    for valida_data_idx, data in enumerate(tqdm(valid_dataset, desc="Generating binary or distance membrane:")):
        # if valida_data_idx == 0:
        #     print('go through first to avoid model failure')
        #     _ = model(data[0])

        print(embryo_names[valida_data_idx], 'input data shape', len(data),data[0].shape)
        # print(np.unique(data[0],return_counts=True))
        assert data[0].shape[0] == 1  # 'test batch must be 1'
        #
        #  go through the network
        pred_bin_save=None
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
            pred_bin_save=(pred_bin* 256).astype(np.uint8)
            print('seg memb output size:', pred_bin_save.shape)

            #  binary prediction
            # =============for regression to save as binary segmentation only======================
            # prob_threshold = 0.9
            # pred_bin[pred_bin > prob_threshold] = 1
            # pred_bin[pred_bin < prob_threshold] = 0
            # ========================================================================================
        save_path = os.path.join(savepath, embryo_names[valida_data_idx].split("_")[0], 'SegMemb',
                                 embryo_names[valida_data_idx].split("_")[0] + '_' +
                                 embryo_names[valida_data_idx].split("_")[
                                     1] + "_segMemb.nii.gz")
        print(save_path)
        nib_save(pred_bin_save, save_path)


def validate(valid_loader, model, savepath=None, names=None, scoring=False, verbose=False, save_format=".nii.gz",
             snapsot=None, postprocess=False, size=None):
    model.eval()
    runtimes = []
    for i, data in enumerate(tqdm(valid_loader, desc="Getting binary membrane:")):
        if scoring:
            target_cpu = data["seg_memb"][0, 0, :, :, :].numpy() if scoring else None
            x, target = data["raw_memb"], data["seg_memb"]  #
        else:
            x, nuc = data[0:2]  #
        #  go through the network
        start_time = time.time()
        pred_bin = model(x, nuc)
        elapsed_time = time.time() - start_time
        runtimes.append(elapsed_time)
        #  Regression only has one channel
        if pred_bin.shape[1] > 1:
            pred_bin = delete_isolate_labels(pred_bin)
            pred_bin = pred_bin.argmax(1)  # [channel, height, width, depth]

        #  binary prediction
        pred_bin = pred_bin.cpu().numpy()
        pred_bin = pred_bin.squeeze().transpose([1, 2, 0])
        pred_bin = resize(pred_bin.astype(np.float), size, mode='constant', cval=0, order=0, anti_aliasing=False)

        #  post process
        if postprocess == True:
            pass  #

        #  save volume and snapshot data
        if snapsot is not None:
            x = x.cpu().numpy()
            x = x.transpose([0, 1, 3, 4, 2])
            image_dict = dict(Raw=x[0, 0, :, 100, :], output_bin=pred_bin[:, 100, :])
            snapsot.show_current_images(image_dict)
        if savepath is not None:
            if "npy" in save_format.lower():
                np.save(os.path.join(savepath, names[i].split("_")[0], "SegMemb", names[i] + "_segMemb"), pred_bin)
            elif "nii.gz" in save_format.lower():
                save_path = os.path.join(savepath, names[i].split("_")[0], "SegMemb", names[i] + "_segMemb.nii.gz")
                nib_save((pred_bin * 256).astype(np.int16), save_path)
