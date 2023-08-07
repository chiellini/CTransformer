import glob
import multiprocessing as mp
import nibabel
import numpy as np

from tqdm import tqdm

from torch_topological.nn import CubicalComplex
from torch_topological.nn import WassersteinDistance
import torch
from scipy.ndimage import distance_transform_edt

# from scipy.ndimage.morphology import distance_transform_edt
import time
#
# from gudhi import CubicalComplex as cpu_CubicalComplex
# from gudhi.wasserstein import wasserstein_distance as cpu_wasserstein_distance
from gtda.homology import CubicalPersistence
from gtda.diagrams import PairwiseDistance, ForgetDimension, Filtering


def multiple_process_calculate_wassertein_distance(predictions, gts, batch_size):
    parameters=[]
    results_these = []
    prediction_volumes = predictions.cpu().detach().numpy().astype(np.float64)

    mp_cpu_num = int(batch_size)
    print('all cpu process is ', mp.cpu_count(), 'we created ', mp_cpu_num)
    mpPool = mp.Pool(mp_cpu_num)
    for batch_idx in range(batch_size):
        # parameters.append([embryo_name, file_name, embryo_average_mask, args.is_nuc_labelled,args.get('mem_edt_threshold', None),args.predict_data_path])
        parameters.append([prediction_volumes[batch_idx, 0, :, :, :], np.load(gts[batch_idx])])
        # q = mp.Queue()
        # p = mp.Process(target=calculate_wasserstein_distance, args=(q,prediction_volumes[batch_idx, 0, :, :, :], np.load(gts[batch_idx]),))
        # p.start()
        # results_these.append(q.get().copy())  # prints "[42, None, 'hello']"
        # p.join()


    for process_this in mpPool.imap(calculate_wasserstein_distance, parameters):
        results_these.append(process_this.copy())
    return results_these


def calculate_wasserstein_distance(para):
    # Create a CubicalPersistence transformer
    # can only deal with h0 and h1
    prediction_volume=para[0]
    gt_persitent_diagram=para[1]

    assert len(gt_persitent_diagram.shape) == 2
    # array2=array2-0.02+np.random.uniform(low=-0.01, high=0.01, size=array2.shape)
    cp1 = CubicalPersistence()
    # Compute the persistence diagrams for the input tensors
    print('calculating pred cubical complese using cpu!!!')
    # print(prediction_volume.shape, 'max value', np.max(prediction_volume))
    start = time.time()
    # dgm1 = cp1.fit_transform_plot(array1[np.newaxis, ...])[0]
    prediction_diagram = cp1.fit_transform(prediction_volume[np.newaxis, ...])[0]
    assert len(prediction_diagram.shape) == 2

    end = time.time()
    print('time usage   ', end - start)

    # cp2 = CubicalPersistence()
    # start = time.time()
    #
    # print('calculating ground cubical complese using cpu!!!')
    # print(gt_persitent_diagram.shape, np.max(gt_persitent_diagram))
    # # dgm2 = cp2.fit_transform_plot(array2[np.newaxis, ...])[0]
    # dgm2 = cp2.fit_transform(gt_persitent_diagram[np.newaxis, ...])[0]
    # end = time.time()
    # print('time usage   ', end - start)

    dgm1_h_arr = prediction_diagram[:, 2].astype(int)
    dgm1_h0_num, dgm1_h1_num = np.unique(dgm1_h_arr, return_counts=True)[1]
    dgm2_h_arr = gt_persitent_diagram[:, 2].astype(int)
    dgm2_h0_num, dgm2_h1_num = np.unique(dgm2_h_arr, return_counts=True)[1]
    if dgm1_h0_num > dgm2_h0_num:
        dgm2_arr_list = np.vsplit(gt_persitent_diagram, np.array([dgm2_h0_num, ]))
        zero_arr_to_add = np.zeros((dgm1_h0_num - dgm2_h0_num, 3))
        dgm2_arr_list.insert(1, zero_arr_to_add)
        gt_persitent_diagram = np.concatenate(dgm2_arr_list)
    elif dgm1_h0_num < dgm2_h0_num:
        dgm1_arr_list = np.vsplit(prediction_diagram, np.array([dgm1_h0_num, ]))
        zero_arr_to_add = np.zeros((dgm2_h0_num - dgm1_h0_num, 3))
        dgm1_arr_list.insert(1, zero_arr_to_add)
        prediction_diagram = np.concatenate(dgm1_arr_list)

    dgm1_h_arr = prediction_diagram[:, 2].astype(int)
    dgm1_h0_num, dgm1_h1_num = np.unique(dgm1_h_arr, return_counts=True)[1]
    dgm2_h_arr = gt_persitent_diagram[:, 2].astype(int)
    dgm2_h0_num, dgm2_h1_num = np.unique(dgm2_h_arr, return_counts=True)[1]
    if dgm1_h1_num > dgm2_h1_num:
        dgm2_arr_list = np.vsplit(gt_persitent_diagram, np.array([dgm2_h0_num, ]))
        zero_arr_to_add = np.zeros((dgm1_h1_num - dgm2_h1_num, 3))
        zero_arr_to_add[:, 2] = 1
        dgm2_arr_list.append(zero_arr_to_add)
        gt_persitent_diagram = np.concatenate(dgm2_arr_list)
    elif dgm1_h1_num < dgm2_h1_num:
        dgm1_arr_list = np.vsplit(prediction_diagram, np.array([dgm1_h0_num, ]))
        zero_arr_to_add = np.zeros((dgm2_h1_num - dgm1_h1_num, 3))
        zero_arr_to_add[:, 2] = 1
        dgm1_arr_list.append(zero_arr_to_add)
        prediction_diagram = np.concatenate(dgm1_arr_list)

    # print(dgm1.shape, dgm2.shape)
    # Create a PairwiseDistance transformer to calculate the Wasserstein distance
    pwd = PairwiseDistance(metric='wasserstein', metric_params={'p': 1})
    # filter_this=ForgetDimension()
    # # Calculate the Wasserstein distance between the persistence diagrams
    wasserstein_dist = pwd.fit_transform(np.array([prediction_diagram, gt_persitent_diagram]))
    # print(wasserstein_dist)

    return wasserstein_dist


def calTopoLoss(pred_image, groundtruth_image, dimension):
    print(pred_image.shape, groundtruth_image.shape)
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
    print('time usage   ', end - start)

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
    topo_loss = topo_losses.mean()
    return topo_loss


if __name__ == "__main__":
    from skimage.transform import resize
    import os

    # raw_memb_path=r'/home/cimda/zelinli/CellAtlas/DataSource/TrainingandEvaluation/training/RawMemb/200113plc1p2_178_rawMemb.nii.gz'
    #
    # gt_tmp_path=r'/home/cimda/zelinli/CellAtlas/DataSource/TrainingandEvaluation/training/SegMemb/200113plc1p2_178_segMemb.nii.gz'
    #
    # raw_data=resize((nibabel.load(raw_memb_path).get_fdata()/256).astype(np.float32),(256,356,224))
    #
    # gt_data=resize(nibabel.load(gt_tmp_path).get_fdata(),(256,356,224),anti_aliasing=False)
    #
    # background_edt = distance_transform_edt(gt_data == 0)  # calculate the distance from backgroud to labelmembrane
    # # print(np.unique(background_edt.astype(int), return_counts=True))
    # background_edt[background_edt > 9] = 9
    # norm_gt_edt = ((9 - background_edt) / 9).astype(np.float32)  # the normalize distance from labelmembrane to backgroud
    #
    #
    # d=calculate_wasserstein_distance(raw_data,norm_gt_edt,is_tensor=False)
    # # d=calTopoLoss(torch.from_numpy(raw_data),torch.from_numpy(norm_gt_edt),3)

    # print(d)

    SegMembFileList = glob.glob(
        os.path.join(r'/home/cimda/zelinli/CellAtlas/DataSource/TrainingandEvaluation/evaluation/SegMemb', '*.nii.gz'))
    for niigz_this in SegMembFileList:
        gt_data = nibabel.load(niigz_this).get_fdata()
        background_edt = distance_transform_edt(gt_data == 0)  # calculate the distance from backgroud to labelmembrane
        # print(np.unique(background_edt.astype(int), return_counts=True))
        background_edt[background_edt > 9] = 9
        norm_gt_edt = ((9 - background_edt) / 9).astype(
            np.float32)  # the normalize distance from labelmembrane to backgroud
        norm_gt_edt = resize(norm_gt_edt, (192, 288, 160), mode='constant', cval=0, order=1, anti_aliasing=True)

        start = time.time()

        cp2 = CubicalPersistence()
        print('calculating ground cubical complese using cpu!!!')
        print(norm_gt_edt.shape, np.max(norm_gt_edt))
        # dgm2 = cp2.fit_transform_plot(array2[np.newaxis, ...])[0]
        dgmgt = cp2.fit_transform(norm_gt_edt[np.newaxis, ...])[0]
        end = time.time()
        print(niigz_this, 'time usage   ', end - start)
        embryo_name_tp = '_'.join(os.path.basename(niigz_this).split('.')[0].split('_')[:2])
        np.save(os.path.join(r'/home/cimda/zelinli/CellAtlas/DataSource/TrainingandEvaluation/evaluation/SegMembEDTPD',
                             embryo_name_tp + '.npy'), dgmgt)

    SegMembFileList = glob.glob(
        os.path.join(r'/home/cimda/zelinli/CellAtlas/DataSource/TrainingandEvaluation/training/SegMemb', '*.nii.gz'))
    for niigz_this in SegMembFileList:
        gt_data = nibabel.load(niigz_this).get_fdata()
        background_edt = distance_transform_edt(gt_data == 0)  # calculate the distance from backgroud to labelmembrane
        # print(np.unique(background_edt.astype(int), return_counts=True))
        background_edt[background_edt > 9] = 9
        norm_gt_edt = ((9 - background_edt) / 9).astype(
            np.float32)  # the normalize distance from labelmembrane to backgroud
        norm_gt_edt = resize(norm_gt_edt, (192, 288, 160), mode='constant', cval=0, order=1, anti_aliasing=True)
        start = time.time()

        cp2 = CubicalPersistence()
        print('calculating ground cubical complese using cpu!!!')
        print(norm_gt_edt.shape, np.max(norm_gt_edt))
        # dgm2 = cp2.fit_transform_plot(array2[np.newaxis, ...])[0]
        dgmgt = cp2.fit_transform(norm_gt_edt[np.newaxis, ...])[0]
        end = time.time()
        print(niigz_this, 'time usage   ', end - start)
        embryo_name_tp = '_'.join(os.path.basename(niigz_this).split('.')[0].split('_')[:2])
        np.save(os.path.join(r'/home/cimda/zelinli/CellAtlas/DataSource/TrainingandEvaluation/training/SegMembEDTPD',
                             embryo_name_tp + '.npy'), dgmgt)
