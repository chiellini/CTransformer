from torch_topological.nn import CubicalComplex
from torch_topological.nn import WassersteinDistance
import torch

def calTopoLoss(pred_obj, true_obj,dimension):
    cubical_complex = CubicalComplex(dim=dimension)
    topo_loss = WassersteinDistance(q=1)
    pers_info_pred = cubical_complex(pred_obj.squeeze())
    pers_info_true = cubical_complex(true_obj.squeeze())

    # pers_info_pred = [
    #     x for x in batch_iter(pers_info_pred, dim=2)
    # ]
    # pers_info_true = [
    #     x for x in batch_iter(pers_info_true, dim=2)
    # ]

    topo_loss = torch.stack([
        topo_loss(pred_batch, true_batch)
        for pred_batch, true_batch in zip(pers_info_pred, pers_info_true)
    ])

    topo_loss = topo_loss.mean()
    # topo_reg = torch.stack([
    #     total_persistence(info.diagram, p=dimension)
    #     for pred_batch in pers_info_pred for info in pred_batch
    # ])
    #
    # topo_loss += topo_reg.mean()
    return 0.000001 * topo_loss