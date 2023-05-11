import numpy as np
from torch_topological.nn import CubicalComplex
from torch_topological.nn import WassersteinDistance
import torch
# from scipy.ndimage.morphology import distance_transform_edt
import time
#
# from gudhi import CubicalComplex as cpu_CubicalComplex
# from gudhi.wasserstein import wasserstein_distance as cpu_wasserstein_distance
from gtda.homology import CubicalPersistence
from gtda.diagrams import PairwiseDistance

def calculate_distance_cubical_complex(tensor1,tensor2):
    # Convert tensor to numpy array
    arrary1 = tensor1.cpu().detach().numpy()
    arrary2 = tensor2.cpu().detach().numpy()

    # print(arrary1.shape,arrary2.shape)
    print('calculating pred cubical complese using cpu!!!')
    print(arrary1.shape)
    start = time.time()
    # Create cubical complex from tensor
    cc1 = cpu_CubicalComplex(dimensions=arrary1.shape, top_dimensional_cells=arrary1.flatten())
    diag1=cc1.persistence()
    end = time.time()
    print('time usage   ',end - start)

    print('calculating ground cubical complese using cpu!!!')
    print(arrary2.shape)
    start = time.time()
    cc2 = cpu_CubicalComplex(dimensions=arrary2.shape, top_dimensional_cells=arrary2.flatten())
    diag2=cc2.persistence()
    end = time.time()
    print('time usage   ', end - start)

    # Compute persistence diagram
    distanceee=cpu_wasserstein_distance(diag1, diag2)
    print(distanceee)
    return distanceee

def calTopoLoss(pred_image, groundtruth_image, dimension, is_cpu=False):
    # print(pred_image.shape , groundtruth_image.shape)
    assert pred_image.shape == groundtruth_image.shape
    # assert len(pred_image.shape) <= dimension+1
    if not is_cpu:
        # https://pytorch-topological.readthedocs.io/en/latest/nn.html
        cubical_complex1 = CubicalComplex(dim=dimension)
        topo_distance_calculator = WassersteinDistance(q=1)
        print('calculating pred cubical complese!!!')
        start = time.time()

        pers_info_pred = cubical_complex1(pred_image.squeeze())

        end = time.time()
        print('time usage   ',end - start)

        print('calculating ground cubical complese!!!')
        start = time.time()
        cubical_complex2 = CubicalComplex(dim=dimension)

        pers_info_true = cubical_complex2(groundtruth_image.squeeze())
        end = time.time()
        print('time usage   ', end - start)

        # if pred_image.shape[0]>1:
        topo_losses = torch.stack([
            topo_distance_calculator(pred_batch, true_batch)
            for pred_batch, true_batch in zip(pers_info_pred, pers_info_true)
        ])
        topo_loss= topo_losses.mean()
        # else:
        #     topo_loss=calculate_distance_cubical_complex(pred_image.squeeze(), groundtruth_image.squeeze())

        # topo_reg = torch.stack([
        #     total_persistence(info.diagram, p=dimension)
        #     for pred_batch in pers_info_pred for info in pred_batch
        # ])
        #
        # topo_loss += topo_reg.mean()
    else:
        if pred_image.shape[0]>1:
            topo_losses = torch.stack([
                calculate_distance_cubical_complex(pred_batch, true_batch)
                for pred_batch, true_batch in zip(pred_image.squeeze(), groundtruth_image.squeeze())
            ])
            topo_loss = topo_losses.mean()
        else:
            topo_loss=calculate_distance_cubical_complex(pred_image.squeeze(), groundtruth_image.squeeze())



    return topo_loss
