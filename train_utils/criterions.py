import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from torchmetrics.functional import dice,cosine_similarity,mean_squared_log_error,mean_squared_error
from torchmetrics.functional.classification import binary_accuracy


# start working on dev and delete useless code
#==================================================
#   different loss functions
#==================================================

# LMSE log mse based on torchmetrics

def torch_bce_loss(output_pred,labeled_mem_nuc_gt):
    loss_instance = torch.nn.BCELoss()
    bce_loss = loss_instance(output_pred, labeled_mem_nuc_gt)
    # print(torch.unique(output_pred))
    # print(torch.unique(labeled_mem_nuc_gt))
    # bce_loss = torch.mean(bce_loss, [1, 2, 3, 4])
    # bce_loss=1/bce_loss-1
    return bce_loss
def torch_binary_accuracy_loss(pred,gt):
    accuracy_tem=binary_accuracy(pred, gt)
    # loss_tem = Variable(1/accuracy_tem, requires_grad=True)
    loss_tem=1/accuracy_tem-1
    loss_tem.requires_grad=True
    return loss_tem

def torch_mse_log_loss(pred,gt):
    return mean_squared_log_error(pred,gt)

def torch_mse_loss(pred,gt):
    return mean_squared_error(pred,gt)

#  MSE loss
def mse_loss(output, target, weight_type):
    bk_sum = (target == 0).sum([1, 2, 3]).float()
    ft_sum = (target != 0).sum([1, 2, 3]).float()

    #  get weights
    if weight_type == "square":
        instance_weights = (bk_sum / (ft_sum + 1e-5))**2
    elif weight_type == "identity":
        instance_weights = (bk_sum / (ft_sum + 1e-5))
    elif weight_type == "sqrt":
        instance_weights = torch.sqrt((bk_sum / (ft_sum + 1e-5)))
    else:
        raise ValueError("Unsupport weight type '{}' for generalized loss".format(weight_type))
    weights = []
    for i in range(target.shape[0]):
        weight0 = (target[i, ...] != 0).float()
        weight = weight0 * instance_weights[i]
        weight[weight0 == 0] = 1
        weights.append(weight)
    loss = 0.5 * (weights * (target - output) ** 2).mean()
    return loss


#  weighted MSE loss
def membrane_weighted_mse_loss(output, target, *args):
    weights = (0.2 * (target - target.min()) + (target - target.min()).mean())
    loss = 0.5 * (weights * (target - output)**2).mean()

    return loss

#  Focal loss
def focal_loss(output, target, alpha=0.25, gamma=2.0):
    #  change data into [N, C]
    target = target.float()
    if output.dim() > 2:
        output = output.view(output.size[0], output.size[1], -1)
        output = output.transpose(1, 2)
        output = output.contiguous().view(-1, output.size(2))  # change into contiguous array
    if output.dim() == 5:
        target = target.contiguous().view(target.size[0],target.size[1], -1)
        target = target.transpose(1, 2)
        target = target.contiguous().view(-1, target.size(2))
    if output.dim() == 4:
        target.target.view(-1)

    logpt = -F.cross_entropy(output, target)
    pt = torch.exp(logpt)
    loss = -((1 - pt) ** gamma) * logpt
    return loss.mean()

#  generalized dice
def generalized_dice_loss(output, target, eps=1e-5, weight_type="square"):
    if target.shape[1] == 1:  # multiple class are combined in on volume
        target = target.squeeze(dim=1)
        n_class = output.shape[1]
        target = expand_target(target, n_class, "softmax")

    output = flatten(output)
    target = flatten(target)
    target_sum = target.sum(-1)
    if weight_type == "square":
        class_weights = 1. / (target_sum * target_sum + eps)
    elif weight_type == "identity":
        class_weights = 1. / (target_sum + eps)
    elif weight_type == "sqrt":
        class_weights = 1. / (torch.sqrt(target_sum) + eps)
    else:
        raise ValueError("Unsupport weight type '{}' for generalized loss".format(weight_type))

    intersect = (output * target).sum(-1)
    intersect_sum = (intersect * class_weights).sum()
    denominator = (output + target).sum(-1)
    denominator_sum = (denominator * class_weights).sum() + eps

    return 1 - 2 * intersect_sum / denominator_sum

#  attention loss.
def attention_MSE_loss(output, target, mask, eps=1e-5, weight_type=None):
    mask = mask.float()
    n_class = output.shape[1]
    if len(target.shape) == 4:  # multiple class are combined in on volume
        #  get weight for soft MSE
        weight_dis = torch.abs(target.unsqueeze(1) - 0)
        for i in range(1, n_class):
            weight_dis = torch.cat((weight_dis, torch.abs(target.unsqueeze(1) - i)), dim=1)
        weight_dis = (weight_dis.float() + n_class)/ (n_class * 2)
        target = one_hot_encode(target, n_class).float()
        mask = mask.unsqueeze(1).repeat(1, n_class, 1, 1, 1)
    output, target, weight_dis, mask = flatten([output, target, weight_dis, mask])
    # target_sum = (target * mask).sum(-1)
    # class_weights = get_weight(target_sum, weight_type)
    # class_wegits = torch.tensor([1, 1, 1, 2, 2, 5]).float().to(output.device)

    return ((torch.abs(output - target) * weight_dis * mask)).sum() / (mask.sum() + eps)

#   attention dice loss
def attention_dice_loss(output, target, mask, eps=1e-5, weight_type="square"):
    mask = mask.float()
    if len(target.shape) == 4:  # multiple class are combined in on volume
        n_class = output.shape[1]
        target = one_hot_encode(target, n_class).float()
        mask = mask.unsqueeze(1).repeat(1, n_class, 1, 1, 1)

    output, target, mask = flatten([output, target, mask])
    target_sum = (target * mask).sum(-1)
    class_weights = get_weight(target_sum, weight_type)

    #  calculate generalized Dice
    intersect = (output * target * mask).sum(-1)
    intersect_sum = (intersect * class_weights).sum()
    denominator = ((output + target)* mask).sum(-1)
    denominator_sum = (denominator * class_weights).sum() + eps

    return 1 - 2 * intersect_sum / denominator_sum

#===================================================
#  function used to calculate the prediction scaore
#===================================================
#   dice loss without softmax
def Dice_score(predict, target, eps=1e-8):
    loss_upper_part = 2 * (predict * target).sum() + eps
    loss_lower_part = predict.sum() + target.sum() + eps
    return loss_upper_part / loss_lower_part

#  dice score after softmax
def softmax_dice_score(predict, target, eps=1e-8):
    pred = predict > 0
    targ = target > 0
    return Dice_score(pred, targ)

#
def VNet_soft_dice_score_loss(predict, target, eps=1e-8):
    # in VNet: soft Dice loss function [30] which is computed in a voxel-wise manner
    num = 2 * (predict * target).sum() + eps
    # the probability of the voxels
    den = torch.pow(predict,2).sum() + torch.pow(target,2).sum() + eps
    # maximaze num / den
    return 1-(num / den)

# # binary softmax dice score
# def binary_channel_vnet_softmax_dice_score(predict, target, eps=1e-8):
#
#     back_groud_weight=0.1
#     fore_ground_weight=0.9
#     # membrane channel
#     fore_ground_num = 2 * (predict[:, 1, :, :, :] * target).sum() + eps
#     fore_ground_den = torch.pow(predict[:, 1, :, :, :], 2).sum() + torch.pow(target, 2).sum() + eps
#     return fore_ground_weight*(fore_ground_den/fore_ground_num)+ # todo how to define back_ground part loss

#===================================================
#   functions used in loss
#===================================================
def expand_target(condensed_data, n_class, mode="softmax"):
    target_size = list(condensed_data.size())
    target_size.insert(1, n_class)
    target_shape = tuple(target_size)
    target_expand = torch.zeros(target_shape)
    if mode.lower() == "softmax":
        target_expand[:, 0, :, :, :] = (condensed_data == 0).float()
        target_expand[:, 1, :, :, :] = (condensed_data == 1).float()
    if mode.lower() == "sigmoid":
        target_expand[:, 1, :, :, :] = (condensed_data == 1).float()
        target_expand[:, 1, :, :, :] = (condensed_data == 2).float()
    return target_expand.to(condensed_data.device)

#  one hot encode
def one_hot_encode(condensed_data, n_class):
    target_size = list(condensed_data.size())
    target_size.insert(1, n_class)
    target_shape = tuple(target_size)
    target_expand = torch.zeros(target_shape)
    target_expand.scatter_(1, condensed_data.cpu().unsqueeze(1), 1)

    return target_expand.to(condensed_data.device)

def flatten(input):
    # has C channel
    assert input.dim() > 3, "Only support volume data flatten"
    if input.dim() == 5:
        C = input.size(1)
        axis_order = (1, 0) + tuple(range(2, input.dim()))
        input = input.permute(axis_order)
    else:
        C = 1
    return input.reshape(C, -1)

def get_weight(target_sum, weight_type):
    """
    Get weights for classes
    :param target_sum:  [C x N]  sum of pixels in each class
    :param weight_type:
    :return:
    """
    if weight_type == "square":
        class_weights = 1. / (target_sum * target_sum + 1e-5)
    elif weight_type == "identity":
        class_weights = 1. / (target_sum + 1e-5)
    elif weight_type == "sqrt":
        class_weights = 1. / (torch.sqrt(target_sum) + 1e-5)
    else:
        raise ValueError("Unsupport weight type '{}' for generalized loss".format(weight_type))

    return class_weights
