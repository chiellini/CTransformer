import nibabel
import numpy as np
from torch_topological.nn import CubicalComplex
from torch_topological.nn import WassersteinDistance
import torch
from scipy.ndimage.morphology import distance_transform_edt

# from scipy.ndimage.morphology import distance_transform_edt
import time
#
# from gudhi import CubicalComplex as cpu_CubicalComplex
# from gudhi.wasserstein import wasserstein_distance as cpu_wasserstein_distance
from gtda.homology import CubicalPersistence
from gtda.diagrams import PairwiseDistance,ForgetDimension,Filtering

# def calculate_distance_cubical_complex(tensor1,tensor2):
#     # Convert tensor to numpy array
#     arrary1 = tensor1.cpu().detach().numpy()
#     arrary2 = tensor2.cpu().detach().numpy()
#
#     # print(arrary1.shape,arrary2.shape)
#     print('calculating pred cubical complese using cpu!!!')
#     print(arrary1.shape)
#     start = time.time()
#     # Create cubical complex from tensor
#     cc1 = cpu_CubicalComplex(dimensions=arrary1.shape, top_dimensional_cells=arrary1.flatten())
#     diag1=cc1.persistence()
#     end = time.time()
#     print('time usage   ',end - start)
#
#     print('calculating ground cubical complese using cpu!!!')
#     print(arrary2.shape)
#     start = time.time()
#     cc2 = cpu_CubicalComplex(dimensions=arrary2.shape, top_dimensional_cells=arrary2.flatten())
#     diag2=cc2.persistence()
#     end = time.time()
#     print('time usage   ', end - start)
#
#     # Compute persistence diagram
#     distanceee=cpu_wasserstein_distance(diag1, diag2)
#     print(distanceee)
#     return distanceee
def calculate_wasserstein_distance(array1, array2,is_tensor=True):
    # Create a CubicalPersistence transformer

    if is_tensor:
        array1 = array1.cpu().detach().numpy().astype(np.float64)
        array2 = array2.cpu().detach().numpy().astype(np.float64)
    # array2=array2-0.02+np.random.uniform(low=-0.01, high=0.01, size=array2.shape)
    cp = CubicalPersistence()

    # Compute the persistence diagrams for the input tensors
    print('calculating pred cubical complese using cpu!!!')
    print(array1.shape,'max value',np.max(array1))
    start = time.time()
    dgm1 = cp.fit_transform_plot(array1[np.newaxis, ...])[0]
    end = time.time()
    print('time usage   ',end - start)

    print('calculating ground cubical complese using cpu!!!')

    print(array2.shape,np.max(array2))
    dgm2 = cp.fit_transform_plot(array2[np.newaxis, ...])[0]
    end = time.time()
    print('time usage   ', end - start)
    print(dgm1,dgm1.shape)
    # print(dgm1.dtype)
    print(dgm2,dgm2.shape)
    # print(dgm2.dtype)
    # Create a PairwiseDistance transformer to calculate the Wasserstein distance
    pwd = PairwiseDistance(metric='wasserstein', metric_params={'p': 1})
    filter_this=ForgetDimension()
    # Calculate the Wasserstein distance between the persistence diagrams
    wasserstein_dist = pwd.fit_transform([filter_this.fit_transform(np.array([dgm1])), filter_this.fit_transform(np.array([dgm2]))])[0, 1]


    return wasserstein_dist
def calTopoLoss(pred_image, groundtruth_image, dimension):
    print(pred_image.shape , groundtruth_image.shape)
    assert pred_image.shape == groundtruth_image.shape
    # # assert len(pred_image.shape) <= dimension+1
    # if not is_cpu:
    #     # https://pytorch-topological.readthedocs.io/en/latest/nn.html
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
    return topo_loss


from skimage.transform import resize

if __name__ == "__main__":
    raw_memb_path=r'/home/cimda/zelinli/CellAtlas/DataSource/TrainingandEvaluation/training/RawMemb/200113plc1p2_178_rawMemb.nii.gz'

    gt_tmp_path=r'/home/cimda/zelinli/CellAtlas/DataSource/TrainingandEvaluation/training/SegMemb/200113plc1p2_178_segMemb.nii.gz'

    raw_data=resize((nibabel.load(raw_memb_path).get_fdata()/256).astype(np.float32),(128,192,112))

    gt_data=resize(nibabel.load(gt_tmp_path).get_fdata(),(128,192,112),anti_aliasing=False)
    background_edt = distance_transform_edt(gt_data == 0)  # calculate the distance from backgroud to labelmembrane
    # print(np.unique(background_edt.astype(int), return_counts=True))
    background_edt[background_edt > 9] = 9
    norm_gt_edt = ((9 - background_edt) / 9).astype(np.float32)  # the normalize distance from labelmembrane to backgroud

    print(np.unique(raw_data),np.unique(norm_gt_edt))

    d=calculate_wasserstein_distance(raw_data,norm_gt_edt,is_tensor=False)
    # d=calTopoLoss(torch.from_numpy(raw_data),torch.from_numpy(norm_gt_edt),3)

    print(d)

