import glob
import os

import numpy as np
import time

from data_utils import datasets
from torch.utils.data import DataLoader
import torch

import seg_metrics.seg_metrics as sg
import SimpleITK as sitk

from segmentation_utils.prediction import validating_seg_memb
from utils.data_io import nib_load
from utils.seg_cell_utils import remap_seg_cell_to_gt


def validate_memb_seg_assembly(this_model, gpu_device, integrated_args,topo_threshold=0.8):
    # =============================================================
    #  generating seg memb niigz files
    # =============================================================
    Dataset = getattr(datasets, integrated_args.valid_dataset_name)
    #  Prepare (or clear) in order to update all files
    if integrated_args.get('workflow_step', None) == '2_VALIDATE':
        # for validation during training
        saving_prediction_path = os.path.join('./OutputData', integrated_args.net + '_validating', 'SegMemb')
        validation_dataset = Dataset(is_input_nuc_channel=integrated_args.is_input_nuc_channel,
                                     transforms=integrated_args.valid_transforms)
    elif integrated_args.get('workflow_step', None) == '5_TopologicalLoss_VALIDATE':
        # for validation during training
        saving_prediction_path = os.path.join('./OutputData', integrated_args.net + '_topoloss_valuating', 'SegMemb')
        validation_dataset = Dataset(datasource_root=integrated_args.valid_data_dir,
                                     seg_membrane_input_root=integrated_args.seg_membrane_input_root,
                                     transforms=integrated_args.valid_transforms)
    elif integrated_args.get('workflow_step', None) == '5_TopologyConstraint_VALIDATE':
        # for validation during training
        saving_prediction_path = os.path.join('./OutputData', integrated_args.net + '_topology_valuating', 'SegMemb')
        validation_dataset = Dataset(is_input_nuc_channel=integrated_args.is_input_nuc_channel,
                                     transforms=integrated_args.valid_transforms)
    else:
        raise Exception('ERROR workflow_step parameter in yaml')

    if not os.path.exists(saving_prediction_path):
        os.makedirs(saving_prediction_path, exist_ok=True)

    validation_loader = DataLoader(
        dataset=validation_dataset,
        batch_size=1,
        shuffle=False,
        # collate_fn=test_set.collate, # control how data is stacked
        num_workers=1,
        pin_memory=True
    )
    print('data validationing ', validation_dataset.get_embryo_names(), len(validation_dataset))
    # the file will save in the segMemb folder
    with torch.no_grad():
        mean_square_error_loss_avg, nll_error_loss_avg, cross_entropy_error_loss_avg, detail_error_dict = validating_seg_memb(
            validation_dataloader=validation_loader,  # dataset loader
            model=this_model,  # model
            gpu_device=gpu_device,
            savepath=saving_prediction_path,  # output folder
            embryo_names=validation_dataset.get_embryo_names(),
            validation_dataset_root=integrated_args.valid_data_dir,
            is_nuc_labelled=integrated_args.get('is_nuc_labelled',False),
            memb_edt_threshold=integrated_args.get('mem_edt_threshold',None),
            is_topo_validating=(integrated_args.get('workflow_step', None) == '5_TopologyConstraint_VALIDATE'),
            topo_threshold=topo_threshold
            # visualizer=visualizer,  # whether keep snap
        )
    # =====================================================================================================

    return mean_square_error_loss_avg, nll_error_loss_avg, cross_entropy_error_loss_avg, detail_error_dict

    # return 0,0,0


def validate_cell_seg_assembly(this_arg):
    # print(this_arg)
    seg_cell_error_list = this_arg['error_saving_list']
    # seg_cell_error_list.append(1111)
    # print(seg_cell_error_list)
    this_lock=this_arg['process_lock']

    embryo_name = this_arg["embryo_name"]
    time_point = this_arg['time_point']
    segCell_pred_file_path = this_arg['path_pred_seg_cell']
    segCell_gt_file_path = this_arg['path_gt_seg_cell']
    # print('running ', embryo_name, time_point)


    t0 = time.time()
    # remap the prediction to gt first
    # print("Start to remap and evaluate ", embryo_name, time_point)  # It will cost about 40 seconds
    remap_seg_cell_to_gt(segCell_pred_file_path, segCell_gt_file_path)

    # use torch metrics for gpu out put in membrane, but cpu here

    # Read images and convert it to numpy array.
    gdth_img = sitk.ReadImage(segCell_gt_file_path)
    gdth_np = sitk.GetArrayFromImage(gdth_img).astype(np.int16)

    pred_img = sitk.ReadImage(segCell_pred_file_path)
    pred_np = sitk.GetArrayFromImage(pred_img).astype(np.int16)  # note: image shape order: (z,y,x)

    spacing = np.array(list(reversed(pred_img.GetSpacing())))  # note: after reverseing,  spacing order =(z,y,x)
    labels = list(np.unique(pred_np))[1:]
    # csv_file = 'metrics.csv'  # or None if do not want to save metrics to csv file
    metrics = sg.write_metrics(labels=labels,  # exclude background if needed
                               gdth_img=gdth_np,
                               pred_img=pred_np,
                               # csv_file=csv_file,  # save results to the csv_file
                               spacing=spacing,  # assign spacing
                               verbose=False,
                               metrics=['dice', 'jaccard'])
    t1 = time.time()
    print(f"It cost {t1 - t0:.2f} seconds to remap pred and compare.", embryo_name, time_point)
    # print(metrics)
    this_lock.acquire()
    seg_cell_error_list.append([embryo_name + '_' + time_point,np.mean(metrics[0]['dice']),
                                                           np.mean(metrics[0]['jaccard']), 0])
    this_lock.release()
    # print(seg_cell_error_list)

    # this_arg.reverse()
