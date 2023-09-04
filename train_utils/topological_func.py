import glob
import multiprocessing as mp
import nibabel
import numpy as np
import setproctitle

from scipy.ndimage import distance_transform_edt

# from scipy.ndimage.morphology import distance_transform_edt
import time

from gudhi.bottleneck import bottleneck_distance
# from gudhi import CubicalComplex as cpu_CubicalComplex
# from gudhi.wasserstein import wasserstein_distance as cpu_wasserstein_distance
from gtda.homology import CubicalPersistence
from gtda.diagrams import PairwiseDistance, ForgetDimension, Filtering

from utils.data_io import nib_save, check_folder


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
        results_these.append(process_this)
    return results_these


def calculate_wasserstein_distance(para):
    # Create a CubicalPersistence transformer
    # can only deal with h0 and h1
    prediction_volume=para[0]
    prediction_binary_volume=np.zeros(prediction_volume.shape)
    prediction_binary_volume[prediction_volume>0.5]=1
    pred_background_edt = distance_transform_edt(prediction_binary_volume == 0)  # calculate the distance from backgroud to labelmembrane
    # print(np.unique(background_edt.astype(int), return_counts=True))
    pred_background_edt[pred_background_edt > 9] = 9
    norm_pred_edt = pred_background_edt.astype(int)
    # norm_pred_edt = (norm_pred_edt* 255).astype(np.int16)
    gt_persitent_diagram=para[1]
    # weight_for_loss=para[2]
    # mean_square_log_error_loss=para[3]

    assert len(gt_persitent_diagram.shape) == 2
    # array2=array2-0.02+np.random.uniform(low=-0.01, high=0.01, size=array2.shape)
    cp_pred = CubicalPersistence((0,1,2))
    # Compute the persistence diagrams for the input tensors
    print('calculating pred cubical complese using cpu!!!')
    # print(prediction_volume.shape, 'max value', np.max(prediction_volume))
    start = time.time()
    # dgm1 = cp1.fit_transform_plot(prediction_volume[np.newaxis, ...])[0]
    prediction_diagram = cp_pred.fit_transform(norm_pred_edt[np.newaxis, ...])[0]
    assert len(prediction_diagram.shape) == 2

    end = time.time()
    print('time usage   ', end - start)

    # birth = gt_persitent_diagram[:, 0]
    # death = gt_persitent_diagram[:, 1]
    # gt_persitent_diagram = gt_persitent_diagram[np.abs(birth - death) > 3, :]
    #
    # birth = prediction_diagram[:, 0]
    # death = prediction_diagram[:, 1]
    # prediction_diagram=prediction_diagram[np.abs(birth - death)>3, :]
    # print(gt_persitent_diagram.shape, prediction_diagram.shape)

    # cp2 = CubicalPersistence()
    # start = time.time()
    #
    # print('calculating ground cubical complese using cpu!!!')
    # print(gt_persitent_diagram.shape, np.max(gt_persitent_diagram))
    # # dgm2 = cp2.fit_transform_plot(array2[np.newaxis, ...])[0]
    # dgm2 = cp2.fit_transform(gt_persitent_diagram[np.newaxis, ...])[0]
    # end = time.time()
    # print('time usage   ', end - start)
    # order 00000

    # # ============calculate watterssin distance================================
    # prediction_h_arr = prediction_diagram[:, 2].astype(int)
    # pred_h0_num, pred_h1_num,pred_h2_num= np.unique(prediction_h_arr, return_counts=True)[1]
    # gt_h_arr = gt_persitent_diagram[:, 2].astype(int)
    # gt_h0_num, gt_h1_num,gt_h2_num = np.unique(gt_h_arr, return_counts=True)[1]
    # if pred_h0_num > gt_h0_num:
    #     # add h0 0 0 0 to the pd
    #     gt_h0_arr=gt_persitent_diagram[:gt_h0_num,:]
    #     gt_h12_arr=gt_persitent_diagram[gt_h0_num:,:]
    #     # dgm2_arr_list = np.vsplit(gt_persitent_diagram, np.array([gt_h0_num, ]))
    #     zero_arr_to_add = np.zeros((pred_h0_num - gt_h0_num, 3))
    #     # dgm2_arr_list.insert(1, zero_arr_to_add)
    #     gt_persitent_diagram = np.concatenate([gt_h0_arr,zero_arr_to_add,gt_h12_arr])
    # elif pred_h0_num < gt_h0_num:
    #     pred_h0_arr = prediction_diagram[:pred_h0_num, :]
    #     pred_h12_arr = prediction_diagram[pred_h0_num:, :]
    #     # dgm1_arr_list = np.vsplit(prediction_diagram, np.array([pred_h0_num, ]))
    #     zero_arr_to_add = np.zeros((gt_h0_num - pred_h0_num, 3))
    #     # dgm1_arr_list.insert(1, zero_arr_to_add)
    #     prediction_diagram = np.concatenate([pred_h0_arr,zero_arr_to_add,pred_h12_arr])
    # # order 111111111
    # prediction_h_arr = prediction_diagram[:, 2].astype(int)
    # pred_h0_num, pred_h1_num, pred_h2_num = np.unique(prediction_h_arr, return_counts=True)[1]
    # gt_h_arr = gt_persitent_diagram[:, 2].astype(int)
    # gt_h0_num, gt_h1_num, gt_h2_num = np.unique(gt_h_arr, return_counts=True)[1]
    # if pred_h1_num > gt_h1_num:
    #     gt_h01_arr = gt_persitent_diagram[:gt_h0_num+gt_h1_num, :]
    #     # gt_h1_arr = gt_persitent_diagram[gt_h0_num:gt_h0_num+gt_h1_num, :]
    #     gt_h2_arr = gt_persitent_diagram[gt_h0_num+gt_h1_num:, :]
    #     # dgm2_arr_list = np.vsplit(gt_persitent_diagram, np.array([gt_h0_num, ]))
    #     zero_arr_to_add = np.zeros((pred_h1_num - gt_h1_num, 3))
    #     zero_arr_to_add[:, 2] = 1
    #     # dgm2_arr_list.append(zero_arr_to_add)
    #     gt_persitent_diagram = np.concatenate([gt_h01_arr,zero_arr_to_add,gt_h2_arr])
    # elif pred_h1_num < gt_h1_num:
    #     pred_h01_arr = prediction_diagram[:pred_h0_num+pred_h1_num, :]
    #     # pred_h1_arr = prediction_diagram[pred_h0_num:pred_h0_num+pred_h1_num, :]
    #     pred_h2_arr = prediction_diagram[pred_h0_num+pred_h1_num:, :]
    #     # dgm1_arr_list = np.vsplit(prediction_diagram, np.array([pred_h0_num, ]))
    #     zero_arr_to_add = np.zeros((gt_h1_num - pred_h1_num, 3))
    #     zero_arr_to_add[:, 2] = 1
    #     # dgm1_arr_list.append(zero_arr_to_add)
    #     prediction_diagram = np.concatenate([pred_h01_arr,zero_arr_to_add,pred_h2_arr])
    # # order 2222222222
    # prediction_h_arr = prediction_diagram[:, 2].astype(int)
    # pred_h0_num, pred_h1_num, pred_h2_num = np.unique(prediction_h_arr, return_counts=True)[1]
    # gt_h_arr = gt_persitent_diagram[:, 2].astype(int)
    # gt_h0_num, gt_h1_num, gt_h2_num = np.unique(gt_h_arr, return_counts=True)[1]
    # if pred_h2_num > gt_h2_num:
    #     # gt_h01_arr = gt_persitent_diagram[:gt_h0_num+gt_h1_num, :]
    #     # gt_h1_arr = gt_persitent_diagram[gt_h1_num:gt_h2_num, :]
    #     # gt_h3_arr = gt_persitent_diagram[gt_h0_num+gt_h1_num:, :]
    #     # dgm2_arr_list = np.vsplit(gt_persitent_diagram, np.array([gt_h0_num, ]))
    #     zero_arr_to_add = np.zeros((pred_h2_num - gt_h2_num, 3))
    #     zero_arr_to_add[:, 2] = 2
    #     # dgm2_arr_list.append(zero_arr_to_add)
    #     gt_persitent_diagram = np.concatenate([gt_persitent_diagram,zero_arr_to_add])
    # elif pred_h2_num < gt_h2_num:
    #     # pred_h01_arr = prediction_diagram[:pred_h0_num+pred_h1_num, :]
    #     # pred_h1_arr = prediction_diagram[pred_h1_num:pred_h2_num, :]
    #     # pred_h3_arr = prediction_diagram[pred_h0_num+pred_h1_num:, :]
    #     # dgm1_arr_list = np.vsplit(prediction_diagram, np.array([pred_h0_num, ]))
    #     zero_arr_to_add = np.zeros((gt_h2_num - pred_h2_num, 3))
    #     zero_arr_to_add[:, 2] = 2
    #     # dgm1_arr_list.append(zero_arr_to_add)
    #     prediction_diagram = np.concatenate([prediction_diagram,zero_arr_to_add])
    #
    # # print(dgm1.shape, dgm2.shape)
    # # Create a PairwiseDistance transformer to calculate the Wasserstein distance
    # pwd = PairwiseDistance(metric='wasserstein', metric_params={'p': 1})
    # # filter_this=ForgetDimension()
    # # # Calculate the Wasserstein distance between the persistence diagrams
    # wasserstein_dist = pwd.fit_transform(np.array([prediction_diagram, gt_persitent_diagram]))
    #
    # # print(wasserstein_dist)
    # # if weight_for_loss is None:
    # #     weight_for_loss=1
    # # if mean_square_log_error_loss is None:
    # #     mean_square_log_error_loss=0
    # return wasserstein_dist
    # #  ================================================================================================

    # ======================Bottleneck distance from GUDHI======================
    print(prediction_diagram.shape,gt_persitent_diagram.shape)
    prediction_h_arr = prediction_diagram[:, 2].astype(int)
    pred_h0_num, pred_h1_num,pred_h2_num= np.unique(prediction_h_arr, return_counts=True)[1]
    pred_h0_pd=prediction_diagram[:pred_h0_num,:2]
    pred_h1_pd=prediction_diagram[pred_h0_num:pred_h0_num+pred_h1_num,:2]
    pred_h2_pd=prediction_diagram[pred_h0_num+pred_h1_num:,:2]

    gt_h_arr = gt_persitent_diagram[:, 2].astype(int)
    gt_h0_num, gt_h1_num,gt_h2_num = np.unique(gt_h_arr, return_counts=True)[1]
    gt_h0_pd=gt_persitent_diagram[:gt_h0_num,:2]
    gt_h1_pd=gt_persitent_diagram[gt_h0_num:gt_h0_num+gt_h1_num,:2]
    gt_h2_pd=gt_persitent_diagram[gt_h0_num+gt_h1_num:,:2]


    h0_bottleneck_dis=bottleneck_distance(pred_h0_pd,gt_h0_pd)
    h1_bottleneck_dis=bottleneck_distance(pred_h1_pd,gt_h1_pd)
    h2_bottleneck_dis=bottleneck_distance(pred_h2_pd,gt_h2_pd)
    print(h0_bottleneck_dis,h1_bottleneck_dis,h2_bottleneck_dis)

    return h0_bottleneck_dis+h1_bottleneck_dis+h2_bottleneck_dis






# def calTopoLoss(pred_image, groundtruth_image, dimension):
#     print(pred_image.shape, groundtruth_image.shape)
#     assert pred_image.shape == groundtruth_image.shape
#     # # assert len(pred_image.shape) <= dimension+1
#     # if not is_cpu:
#     #     # https://pytorch-topological.readthedocs.io/en/latest/nn.html
#     cubical_complex1 = CubicalComplex(dim=dimension)
#     topo_distance_calculator = WassersteinDistance(q=1)
#     print('calculating pred cubical complese!!!')
#     start = time.time()
#     pers_info_pred = cubical_complex1(pred_image.squeeze())
#
#     end = time.time()
#     print('time usage   ', end - start)
#
#     print('calculating ground cubical complese!!!')
#     start = time.time()
#     cubical_complex2 = CubicalComplex(dim=dimension)
#
#     pers_info_true = cubical_complex2(groundtruth_image.squeeze())
#     end = time.time()
#     print('time usage   ', end - start)
#
#     # if pred_image.shape[0]>1:
#     topo_losses = torch.stack([
#         topo_distance_calculator(pred_batch, true_batch)
#         for pred_batch, true_batch in zip(pers_info_pred, pers_info_true)
#     ])
#     topo_loss = topo_losses.mean()
#     return topo_loss

def generate_ground_truth_pd(para):
    niigz_this_, sub_folder_this=para
    gt_data = nibabel.load(niigz_this_).get_fdata()
    gt_data = (resize(gt_data, (256, 384, 128), mode='constant', cval=0, order=0,anti_aliasing=False))
    background_edt = distance_transform_edt(gt_data == 0)  # calculate the distance from backgroud to labelmembrane
    embryo_name_tp = '_'.join(os.path.basename(niigz_this_).split('.')[0].split('_')[:2])

    setproctitle.setproctitle("{} gt pd".format(embryo_name_tp))
    # print(np.unique(background_edt.astype(int), return_counts=True))
    background_edt[background_edt > 9] = 9
    background_edt=background_edt.astype(int)
    # norm_gt_edt = (background_edt / 5).astype(np.float64)  # the normalize distance from labelmembrane to backgroud
    # norm_gt_edt_ = (norm_gt_edt*255).astype(np.int16)
    # print(np.unique(norm_gt_edt_,return_counts=True),norm_gt_edt_.shape)
    # interpolation.
    # 0: Nearest - neighbor
    # 1: Bi - linear(default)
    # 2: Bi - quadratic
    # 3: Bi - cubic
    # 4: Bi - quartic
    # 5: Bi - quintic
    # WE DO CALCULATE THE CUBICAL COMPLEXES ON THE GREYSCALE IMAGES/EDT IMAGES
    # for testing, z only could be 128, as well as the 4 step gpu memory problem
    # norm_gt_edt = (norm_gt_edt* 255).astype(np.int16)

    saving_npy = os.path.join(
        r'/home/cimda/zelinli/CellAtlas/DataSource/TrainingandEvaluation/{}/SegMembEDTPD'.format(sub_folder_this),
        embryo_name_tp + '.npy')
    start = time.time()
    cp2 = CubicalPersistence((0, 1, 2))
    print('calculating ground cubical complese using cpu!!!')
    print(background_edt.shape, np.max(background_edt))
    dgmgt = cp2.fit_transform(background_edt[np.newaxis, ...])[0]

    # dgmgt = cp2.fit_transform_plot(norm_gt_edt[np.newaxis, ...])[0]
    print(dgmgt.shape)
    end = time.time()
    print(os.path.basename(saving_npy), 'EDT time usage   ', end - start)
    check_folder(saving_npy)
    np.save(saving_npy, dgmgt)


if __name__ == "__main__":
    from skimage.transform import resize
    import os

    mp_cpu_num = int(24)
    print('all cpu process is ', mp.cpu_count(), 'we created ', mp_cpu_num)
    mpPool = mp.Pool(mp_cpu_num)
    pd_gt_parameters=[]

    # print(d)
    for sub_folder in ['training','evaluation']:
        SegMembFileList = glob.glob(
            os.path.join(r'/home/cimda/zelinli/CellAtlas/DataSource/TrainingandEvaluation/{}/SegMemb'.format(sub_folder), '*.nii.gz'))
        for niigz_this in SegMembFileList:
            pd_gt_parameters.append([niigz_this,sub_folder])
    print(pd_gt_parameters,len(pd_gt_parameters))
    for process_this in mpPool.imap(generate_ground_truth_pd, pd_gt_parameters):
        print(process_this)
        # results_these.append(process_this.copy())



