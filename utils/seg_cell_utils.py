
import numpy as np
from scipy.optimize import linear_sum_assignment

from utils.data_io import nib_load, nib_save


def remap_seg_cell_to_gt(segCell_pred_file_path,segCell_gt_file_path):
    pred_volume = nib_load(segCell_pred_file_path)
    gt_volume = nib_load(segCell_gt_file_path)

    pred2target = pair_labels(pred_volume, gt_volume)
    # print('prediction seg to ground truth pair list ', pred2target)

    target_max = gt_volume.max()
    pred_id_list = list(np.unique(pred_volume))[1:]
    # target_id_list = list(np.unique(target_embryo))[1:]

    reassigned_pred_volume = np.zeros_like(pred_volume)
    left_labels = pred_id_list.copy()
    for pred_id, target_id in pred2target.items():
        overlap_mask = np.logical_and(pred_volume == pred_id, gt_volume == target_id)
        # # check if all segmented in background
        # overlap_mask_with_0 = np.logical_and(pred_embryo == pred_id, target_embryo == 0)
        #
        #
        # if (overlap_mask_with_0.sum()+3)> (pred_embryo == pred_id).sum():
        #     print(pred_id,target_id)
        #     print(overlap_mask_with_0.sum())
        #     print((pred_embryo == pred_id).sum())
        #     left_labels.remove(pred_id)
        #     this_mapping_dict[int(0)] = int(pred_id)
        #
        #     continue

        if overlap_mask.sum() == 0:
            continue
        left_labels.remove(pred_id)
        reassigned_pred_volume[pred_volume == pred_id] = target_id
        # this_mapping_dict[int(target_id)] = int(pred_id)
    if len(left_labels) > 0:
        for left_label in left_labels:
            target_max += 1
            reassigned_pred_volume[pred_volume == left_label] = target_max
            # this_mapping_dict[int(target_max)] = int(left_label)
    nib_save(reassigned_pred_volume.astype(np.int16),segCell_pred_file_path)
    # with open(pred_file_path.replace(".nii.gz", ".txt"), 'w') as f:
    #     f.write(json.dumps(this_mapping_dict))
    # save_file = pred_file_path.replace(".nii.gz", "_uni.nii.gz")
    # nib_save(save_file, reassigned_pred_volume.astype(np.uint16))
    # return reassigned_pred_volume

def pair_labels(pred, target):
    """Pairwise the labels between pred and target"""
    target = np.copy(target)  # ? do we need this
    pred = np.copy(pred)
    target_id_list = list(np.unique(target))
    pred_id_list = list(np.unique(pred))
    # print(np.unique(target,return_counts=True))
    # print(np.unique(pred,return_counts=True))

    target_masks = {}
    for t in target_id_list:
        if t==0:
            continue
        t_mask = np.array(target == t, np.uint8)
        target_masks[t]=t_mask

    pred_masks = {}
    pred_dict_id_to_list_order={}
    for tmp_idx_p,p in enumerate(pred_id_list):
        if p==0:
            continue
        p_mask = np.array(pred == p, np.uint8)
        pred_masks[p]=p_mask
        pred_dict_id_to_list_order[p]=tmp_idx_p


    # prefill with value
    pairwise_inter = np.zeros([len(target_id_list) - 1,
                               len(pred_id_list) - 1], dtype=np.float64)
    pairwise_union = np.zeros([len(target_id_list) - 1,
                               len(pred_id_list) - 1], dtype=np.float64)


    # caching pairwise
    for t_idx,target_id in enumerate(target_id_list[1:]):  # 0-th is background
        # print(t_idx,target_id)
        t_mask = target_masks[target_id]
        pred_target_overlap = pred[t_mask > 0]
        pred_target_overlap_id = np.unique(pred_target_overlap)
        pred_target_overlap_id = list(pred_target_overlap_id)

        for pred_id in pred_target_overlap_id:
            if pred_id == 0:  # ignore
                continue
            p_mask = pred_masks[pred_id]
            total = (t_mask + p_mask).sum()
            # overlaping background
            inter = (t_mask * p_mask).sum()
            p_idx=pred_dict_id_to_list_order[pred_id]-1 # t_idx has been -1 for target_id_list[1:]
            pairwise_inter[t_idx, p_idx] = inter
            pairwise_union[t_idx, p_idx] = total - inter
    #
    pairwise_iou = pairwise_inter / (pairwise_union + 1.0e-6)
    # Munkres pairing to find maximal unique pairing
    paired_target, paired_pred = linear_sum_assignment(-pairwise_iou)
    # print(pairwise_iou)
    # print(paired_target)
    # print(paired_pred)
    pred_labels = pred_id_list[1:]
    target_labels = target_id_list[1:]
    pred2target_dict = {pred_labels[pred_idx]:target_labels[target_label_idx] for pred_idx, target_label_idx in zip(paired_pred, paired_target)}

    return pred2target_dict

#
# def relabel_instance(inst):
#     out_inst = inst.copy()
#     labels = sorted(np.unique(out_inst).tolist())
#     # labels.remove(0)
#     for idx, label in enumerate(labels):
#         out_inst[out_inst == label] = idx
#
#     return out_inst