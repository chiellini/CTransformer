import glob
import multiprocessing as mp
# from multiprocessing import Process, Queue

import nibabel
import numpy as np
import setproctitle
from skimage.transform import resize
import os
from scipy.ndimage import distance_transform_edt, binary_dilation

# from scipy.ndimage.morphology import distance_transform_edt
import time

from gudhi.bottleneck import bottleneck_distance
# from gudhi import CubicalComplex as cpu_CubicalComplex
# from gudhi.wasserstein import wasserstein_distance as cpu_wasserstein_distance
from gtda.homology import CubicalPersistence
from gtda.diagrams import Scaler
from gtda.images import RadialFiltration, DilationFiltration
from torch_topological.nn import CubicalComplex
from torch_topological.nn import WassersteinDistance
import torch

from utils.data_io import nib_save, check_folder


def multiple_process_1_calculate_ph_distance(predictions, gts, batch_size):
    parameters = []
    results_these = []
    prediction_volumes = predictions.cpu().detach().numpy().astype(np.float64)
    gt_volumes = gts.cpu().detach().numpy().astype(np.uint8)

    mp_cpu_num = int(batch_size)
    print('all cpu process is ', mp.cpu_count(), 'we created ', mp_cpu_num, ' to calculate cubical persistemce')
    mpPool = mp.Pool(mp_cpu_num)
    for batch_idx in range(mp_cpu_num):
        if int(os.path.basename(gts[batch_idx]).split('.')[0].split('_')[1]) > 100:
            dilation_iter_n = 1
        elif int(os.path.basename(gts[batch_idx]).split('.')[0].split('_')[1]) < 50:
            dilation_iter_n = 5
        else:
            dilation_iter_n = 2
        # parameters.append([embryo_name, file_name, embryo_average_mask, args.is_nuc_labelled,args.get('mem_edt_threshold', None),args.predict_data_path])
        parameters.append(
            [prediction_volumes[batch_idx, 0, :, :, :], gt_volumes[batch_idx, 0, :, :, :], dilation_iter_n])

    for process_this in mpPool.imap(calculate_ph_distance_1, parameters):
        results_these.append(process_this)
    return results_these


def multiple_process_4_calculate_ph_distance(predictions, gts, batch_size):
    parameters = []
    results_these = []
    prediction_volumes = predictions.cpu().detach().numpy().astype(np.float64)

    mp_cpu_num = int(batch_size)
    print('all cpu process is ', mp.cpu_count(), 'we created ', mp_cpu_num, ' to calculate cubical persistemce')
    mpPool = mp.Pool(mp_cpu_num)
    for batch_idx in range(batch_size):
        if int(os.path.basename(gts[batch_idx]).split('.')[0].split('_')[1]) > 100:
            dilation_iter_n = 1
        elif int(os.path.basename(gts[batch_idx]).split('.')[0].split('_')[1]) < 50:
            dilation_iter_n = 5
        else:
            dilation_iter_n = 2
        # parameters.append([embryo_name, file_name, embryo_average_mask, args.is_nuc_labelled,args.get('mem_edt_threshold', None),args.predict_data_path])
        parameters.append([prediction_volumes[batch_idx, 0, :, :, :], np.load(gts[batch_idx]), dilation_iter_n])
        # q = mp.Queue()
        # p = mp.Process(target=calculate_wasserstein_distance, args=(q,prediction_volumes[batch_idx, 0, :, :, :], np.load(gts[batch_idx]),))
        # p.start()
        # results_these.append(q.get().copy())  # prints "[42, None, 'hello']"
        # p.join()

    for process_this in mpPool.imap(calculate_ph_distance_4, parameters):
        results_these.append(process_this)
    return results_these


def calculate_ph_distance_4(para):
    # Create a CubicalPersistence transformer
    # can only deal with h0 and h1
    prediction_volume = para[0]
    gt_persitent_diagram = para[1]
    dilation_iter_n = para[2]
    prediction_binary_volume = np.zeros(prediction_volume.shape)
    prediction_binary_volume[prediction_volume > 0.2] = 1

    prediction_binary_volume = binary_dilation(prediction_binary_volume, iterations=dilation_iter_n)
    # radial_filtration = RadialFiltration(center=np.array([10, 10, 10]))
    # pred_volume_filtration = radial_filtration.fit_transform(prediction_binary_volume[np.newaxis, ...])
    dilation_filtration = DilationFiltration(n_iterations=1)
    pred_volume_filtration = dilation_filtration.fit_transform(prediction_binary_volume[np.newaxis, ...])

    # pred_background_edt = distance_transform_edt(prediction_binary_volume == 0)  # calculate the distance from backgroud to labelmembrane
    # # print(np.unique(background_edt.astype(int), return_counts=True))
    # pred_background_edt[pred_background_edt > 9] = 9
    # norm_pred_edt = pred_background_edt.astype(int)
    # norm_pred_edt = (norm_pred_edt* 255).astype(np.int16)
    # weight_for_loss=para[2]
    # mean_square_log_error_loss=para[3]

    assert len(gt_persitent_diagram.shape) == 2
    # array2=array2-0.02+np.random.uniform(low=-0.01, high=0.01, size=array2.shape)
    cp_pred = CubicalPersistence((0, 1, 2))
    # Compute the persistence diagrams for the input tensors
    # print('calculating pred cubical complese using cpu!!!')
    # print(prediction_volume.shape, 'max value', np.max(prediction_volume))
    start = time.time()
    # dgm1 = cp1.fit_transform_plot(prediction_volume[np.newaxis, ...])[0]
    prediction_diagram = cp_pred.fit_transform(pred_volume_filtration)
    assert len(prediction_diagram.shape) == 3

    scaler = Scaler()
    scaled_pred_cubical_pd = scaler.fit_transform(prediction_diagram)[0]

    end = time.time()
    print('time usage   ', end - start)

    # birth = gt_persitent_diagram[:, 0]
    # death = gt_persitent_diagram[:, 1]
    # gt_persitent_diagram = gt_persitent_diagram[np.abs(birth - death) > 0.1, :]
    #
    # birth = scaled_pred_cubical_pd[:, 0]
    # death = scaled_pred_cubical_pd[:, 1]
    # scaled_pred_cubical_pd=scaled_pred_cubical_pd[np.abs(birth - death)>0.1, :]
    # print(gt_persitent_diagram.shape, scaled_pred_cubical_pd.shape)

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
    print(scaled_pred_cubical_pd.shape, gt_persitent_diagram.shape)
    prediction_h_arr = scaled_pred_cubical_pd[:, 2].astype(int)
    # pd_d_list=

    pred_h0_num, pred_h1_num, pred_h2_num = np.unique(prediction_h_arr, return_counts=True)[1]
    pred_h0_pd = scaled_pred_cubical_pd[:pred_h0_num, :2]
    pred_h1_pd = scaled_pred_cubical_pd[pred_h0_num:pred_h0_num + pred_h1_num, :2]
    pred_h2_pd = scaled_pred_cubical_pd[pred_h0_num + pred_h1_num:, :2]
    birth = pred_h2_pd[:, 0]
    death = pred_h2_pd[:, 1]
    pred_h2_pd = pred_h2_pd[np.abs(birth - death) > 0.1, :]

    gt_h_arr = gt_persitent_diagram[:, 2].astype(int)
    gt_h0_num, gt_h1_num, gt_h2_num = np.unique(gt_h_arr, return_counts=True)[1]
    gt_h0_pd = gt_persitent_diagram[:gt_h0_num, :2]
    gt_h1_pd = gt_persitent_diagram[gt_h0_num:gt_h0_num + gt_h1_num, :2]
    gt_h2_pd = gt_persitent_diagram[gt_h0_num + gt_h1_num:, :2]
    birth = gt_h2_pd[:, 0]
    death = gt_h2_pd[:, 1]
    gt_h2_pd = gt_h2_pd[np.abs(birth - death) > 0.1, :]

    #
    h0_bottleneck_dis = bottleneck_distance(pred_h0_pd, gt_h0_pd)
    h1_bottleneck_dis = bottleneck_distance(pred_h1_pd, gt_h1_pd)
    h2_bottleneck_dis = bottleneck_distance(pred_h2_pd, gt_h2_pd)
    print(pred_h2_num, gt_h2_num, abs(pred_h2_num - gt_h2_num), h0_bottleneck_dis, h1_bottleneck_dis, h2_bottleneck_dis)
    #
    # return h2_bottleneck_dis

    return abs(pred_h2_num - gt_h2_num)


def calculate_ph_distance_1(para):
    # Create a CubicalPersistence transformer
    # can only deal with h0 and h1
    prediction_volume = para[0]
    gt_binary_volume = para[1]
    dilation_iter_n = para[2]
    prediction_binary_volume = np.zeros(prediction_volume.shape)
    prediction_binary_volume[prediction_volume > 0.9] = 1

    prediction_binary_volume = binary_dilation(prediction_binary_volume, iterations=dilation_iter_n)
    radial_filtration = RadialFiltration(center=np.array([10, 10, 10]))
    pred_volume_filtration = radial_filtration.fit_transform(prediction_binary_volume[np.newaxis, ...])

    gt_binary_volume = binary_dilation(gt_binary_volume, iterations=dilation_iter_n)
    radial_filtration = RadialFiltration(center=np.array([10, 10, 10]))
    gt_volume_filtration = radial_filtration.fit_transform(gt_binary_volume[np.newaxis, ...])

    q = mp.Queue()
    processes = []
    rets = []
    p_pred = mp.Process(target=mp_calculate_ph, args=(q, pred_volume_filtration,))
    processes.append(p_pred)
    p_pred.start()
    p_gt = mp.Process(target=mp_calculate_ph, args=(q, gt_volume_filtration,))
    processes.append(p_gt)
    p_gt.start()
    for p in processes:
        ret = q.get()  # will block
        rets.append(ret)
    for p in processes:
        p.join()
    scaled_pred_cubical_pd = rets[0]
    gt_persitent_diagram = rets[1]

    # ======================Bottleneck distance from GUDHI======================
    print(scaled_pred_cubical_pd.shape, gt_persitent_diagram.shape)
    prediction_h_arr = scaled_pred_cubical_pd[:, 2].astype(int)
    pred_h0_num, pred_h1_num, pred_h2_num = np.unique(prediction_h_arr, return_counts=True)[1]
    pred_h0_pd = scaled_pred_cubical_pd[:pred_h0_num, :2]
    pred_h1_pd = scaled_pred_cubical_pd[pred_h0_num:pred_h0_num + pred_h1_num, :2]
    pred_h2_pd = scaled_pred_cubical_pd[pred_h0_num + pred_h1_num:, :2]

    gt_h_arr = gt_persitent_diagram[:, 2].astype(int)
    gt_h0_num, gt_h1_num, gt_h2_num = np.unique(gt_h_arr, return_counts=True)[1]
    gt_h0_pd = gt_persitent_diagram[:gt_h0_num, :2]
    gt_h1_pd = gt_persitent_diagram[gt_h0_num:gt_h0_num + gt_h1_num, :2]
    gt_h2_pd = gt_persitent_diagram[gt_h0_num + gt_h1_num:, :2]

    #
    h0_bottleneck_dis = bottleneck_distance(pred_h0_pd, gt_h0_pd)
    h1_bottleneck_dis = bottleneck_distance(pred_h1_pd, gt_h1_pd)
    h2_bottleneck_dis = bottleneck_distance(pred_h2_pd, gt_h2_pd)
    print(pred_h2_num, gt_h2_num, h0_bottleneck_dis, h1_bottleneck_dis, h2_bottleneck_dis)

    return h2_bottleneck_dis


def mp_calculate_ph(queue, volume_filtration):
    cp_pred = CubicalPersistence((0, 1, 2))
    start = time.time()
    ph = cp_pred.fit_transform(volume_filtration)
    assert len(ph.shape) == 3
    scaler = Scaler()
    scaled_cubical_pd = scaler.fit_transform(ph)[0]
    end = time.time()
    print('time usage   ', end - start)
    queue.put(scaled_cubical_pd)


def generate_ground_truth_pd(para):
    niigz_this_, sub_folder_this = para
    gt_data = nibabel.load(niigz_this_).get_fdata()
    gt_data = resize(gt_data, (256, 384, 128), mode='constant', cval=0, order=0, anti_aliasing=False)

    if int(os.path.basename(niigz_this_).split('_')[1]) > 100:
        dilation_iter_n = 1
    elif int(os.path.basename(niigz_this_).split('_')[1]) < 50:
        dilation_iter_n = 5
    else:
        dilation_iter_n = 2
    gt_data = binary_dilation(gt_data, iterations=dilation_iter_n)

    # background_edt = distance_transform_edt(gt_data == 0)  # calculate the distance from backgroud to labelmembrane
    embryo_name_tp = '_'.join(os.path.basename(niigz_this_).split('.')[0].split('_')[:2])

    # setproctitle.setproctitle("{} gt pd".format(embryo_name_tp))
    # print(np.unique(background_edt.astype(int), return_counts=True))
    # background_edt[background_edt > 9] = 9
    # background_edt=background_edt.astype(int)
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
    # radial_filtration = RadialFiltration(center=np.array([1, 1, 1]))
    # volume_filtration = radial_filtration.fit_transform(gt_data[np.newaxis, ...])
    dilation_filtration = DilationFiltration(n_iterations=1)
    volume_filtration = dilation_filtration.fit_transform(gt_data[np.newaxis, ...])

    # print(volume_filtration.shape)
    saving_npy = os.path.join(
        r'/home/cimda/zelinli/CellAtlas/DataSource/TrainingandEvaluation/{}/SegMembEDTPD'.format(sub_folder_this),
        embryo_name_tp + '.npy')
    start = time.time()
    cp2 = CubicalPersistence((0, 1, 2))
    # print('calculating ground cubical complese using cpu!!!')
    print(volume_filtration.shape, np.max(volume_filtration))
    volume_cubical_pd = cp2.fit_transform(volume_filtration)

    # dgmgt = cp2.fit_transform_plot(background_edt[np.newaxis, ...])[0]
    end = time.time()
    gt_h_arr = volume_cubical_pd[0, :, 2].astype(int)
    h_numbers_tmp = np.unique(gt_h_arr, return_counts=True)[1]
    # gt_h0_num, gt_h1_num, gt_h2_num =
    print(os.path.basename(saving_npy), 'EDT time usage   ', end - start, volume_cubical_pd.shape,
          ' (0) (1) (2) number ', h_numbers_tmp)

    scaler = Scaler()
    scaled_cubical_pd = scaler.fit_transform(volume_cubical_pd)[0]
    # print(os.path.basename(saving_npy),)

    # print()
    check_folder(saving_npy)
    np.save(saving_npy, scaled_cubical_pd)


def wassertein_distance_torch_gt_pred(queue_this,volume_pred, volume_gt,visualizer_this=None):

    norm_pred_edt = np.full(volume_pred.shape, 9)
    threshold_0_semi_surpervised = 0.93  # find the best threshold from 0.95-0.85, interval 0.01
    norm_pred_edt[volume_pred > (threshold_0_semi_surpervised - 0.63)] = 9
    norm_pred_edt[volume_pred > (threshold_0_semi_surpervised - 0.56)] = 8
    norm_pred_edt[volume_pred > (threshold_0_semi_surpervised - 0.49)] = 7
    norm_pred_edt[volume_pred > (threshold_0_semi_surpervised - 0.42)] = 6
    norm_pred_edt[volume_pred > (threshold_0_semi_surpervised - 0.35)] = 5
    norm_pred_edt[volume_pred > (threshold_0_semi_surpervised - 0.28)] = 4
    norm_pred_edt[volume_pred > (threshold_0_semi_surpervised - 0.21)] = 3
    norm_pred_edt[volume_pred > (threshold_0_semi_surpervised - 0.14)] = 2
    norm_pred_edt[volume_pred > (threshold_0_semi_surpervised - 0.07)] = 1
    norm_pred_edt[volume_pred > threshold_0_semi_surpervised] = 0

    # print(np.unique(volume_gt))
    volume_gt_tem=np.zeros(volume_gt.shape)
    volume_gt_tem[volume_gt>0.95]=1
    gt_background_edt = distance_transform_edt(volume_gt_tem == 0)  # calculate the distance from backgroud to labelmembrane
    gt_background_edt[gt_background_edt > 9] = 9

    slice_num = gt_background_edt.shape[-1] // 2
    if visualizer_this is not None:
        image_dict = dict(pred_edt_topo=norm_pred_edt[:,:,slice_num].astype(float)/9,
                          target_edt_topo=gt_background_edt[:,:,slice_num].astype(float)/9)

        visualizer_this.show_current_images(image_dict)
    loss_fn = WassersteinDistance(q=3)

    cubical_complex = CubicalComplex()
    persistence_information_target = cubical_complex(torch.as_tensor(gt_background_edt, dtype=torch.float))
    persistence_information_target = persistence_information_target[0]
    persistence_information = cubical_complex(torch.as_tensor(norm_pred_edt, dtype=torch.float))
    persistence_information = persistence_information[0]

    loss_topo_this = loss_fn(
        persistence_information,
        persistence_information_target
    )
    # queue_this.put(loss_topo_this)
    return loss_topo_this


def wasserstein_distance_torch(output_pred, labeled_mem_nuc_gt, batch_size,is_connect_visdom,visdom_visualizer):
    predictions = output_pred.cpu().detach().numpy().astype(np.float64)
    gts = labeled_mem_nuc_gt.cpu().detach().numpy().astype(np.float64)
    # processes=[]
    # queues=[]
    results=[]
    for idx_mp in range(batch_size):
        # q_this = mp.Queue()
        # p_this = mp.Process(target=wassertein_distance_torch_gt_pred, args=(q_this, predictions[idx_mp,0],gts[idx_mp,0],))
        # p_this.start()
        # processes.append(p_this)
        # queues.append(q_this)
        if is_connect_visdom:
            results.append(wassertein_distance_torch_gt_pred(None, predictions[idx_mp, 0], gts[idx_mp, 0],visdom_visualizer))
        else:
            results.append(wassertein_distance_torch_gt_pred(None, predictions[idx_mp,0],gts[idx_mp,0]))
    return sum(results)/len(results)
    # for idx_mp in range(batch_size):
    #     processes[idx_mp].join()
    # return [que_tem.get() for que_tem in queues]


if __name__ == "__main__":

    mp_cpu_num = int(16)
    print('all cpu process is ', mp.cpu_count(), 'we created ', mp_cpu_num)
    mpPool = mp.Pool(mp_cpu_num)
    pd_gt_parameters = []

    # print(d)
    for sub_folder in ['training', 'evaluation']:
        SegMembFileList = glob.glob(
            os.path.join(
                r'/home/cimda/zelinli/CellAtlas/DataSource/TrainingandEvaluation/{}/SegMemb'.format(sub_folder),
                '*.nii.gz'))
        for niigz_this in SegMembFileList:
            pd_gt_parameters.append([niigz_this, sub_folder])
    print(pd_gt_parameters, len(pd_gt_parameters))
    for process_this in mpPool.imap(generate_ground_truth_pd, pd_gt_parameters):
        pass
        # print(process_this)
        # results_these.append(process_this.copy())
