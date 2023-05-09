import numpy as np
from torch_topological.nn import CubicalComplex
from torch_topological.nn import WassersteinDistance
import torch
from scipy.ndimage.morphology import distance_transform_edt


def calTopoLoss(pred_image, groundtruth_image, dimension, edt_threshold=9):
    print(pred_image.shape , groundtruth_image.shape)
    assert pred_image.shape == groundtruth_image.shape
    assert len(pred_image.shape) <= dimension+1

    # https://pytorch-topological.readthedocs.io/en/latest/nn.html
    cubical_complex = CubicalComplex(dim=dimension)
    topo_distance_calculator = WassersteinDistance(q=1)
    print('calculating cubical complese!!!')
    pers_info_pred = cubical_complex(pred_image.squeeze())
    pers_info_true = cubical_complex(groundtruth_image.squeeze())

    # pers_info_pred = [
    #     x for x in batch_iter(pers_info_pred, dim=2)
    # ]
    # pers_info_true = [
    #     x for x in batch_iter(pers_info_true, dim=2)
    # ]

    topo_losses = torch.stack([
        topo_distance_calculator(pred_batch, true_batch)
        for pred_batch, true_batch in zip(pers_info_pred, pers_info_true)
    ])

    topo_loss= topo_losses.mean()
    # topo_reg = torch.stack([
    #     total_persistence(info.diagram, p=dimension)
    #     for pred_batch in pers_info_pred for info in pred_batch
    # ])
    #
    # topo_loss += topo_reg.mean()
    return topo_loss
