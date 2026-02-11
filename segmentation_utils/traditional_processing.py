import os



from scipy import ndimage
import numpy as np
from skimage.morphology import ball
from tqdm import tqdm
import multiprocessing as mp

from utils.data_io import nib_load, nib_save


def embryo_egg_edge_generation(segmented_membrane_volume):
    # check is binary or not
    is_binary_seg = len(np.unique(segmented_membrane_volume)) == 2
    if is_binary_seg:
        binary_seg_this = segmented_membrane_volume
        cell_membrane_whole = ndimage.binary_closing(binary_seg_this, iterations=16)
    else:
        # max_value_half = 256*0.6

        max_value_half = np.max(segmented_membrane_volume) * 0.33
        binary_seg_this = np.zeros(segmented_membrane_volume.shape)
        binary_seg_this[segmented_membrane_volume > max_value_half] = 1

        from utils.data_io import nib_load, nib_save
        structure_this = ball(3)  # key !!!!!!! i think 5 is better
        # 1. ====opening===== eliminate the noise!
        cell_membrane_opening = ndimage.binary_opening(binary_seg_this, structure=structure_this)
        nib_save(cell_membrane_opening.astype(np.uint16), '/home/cimda/Desktop/opening.nii.gz')
        # 2. ====closing=====
        # cell_membrane_whole = ndimage.binary_closing(binary_seg_this, iterations=16)
        structure_this = ball(10)
        padded_seg_this = np.pad(binary_seg_this, ((20, 20), (20, 20), (20, 20)), 'constant')
        cell_membrane_closing = ndimage.binary_closing(padded_seg_this, structure=structure_this)[20:-20, 20:-20,
                                20:-20]
        nib_save(cell_membrane_closing.astype(np.uint16), '/home/cimda/Desktop/closing.nii.gz')

        # 3. ====logical_and and closing=======
        logicaland_seg_this = np.logical_and(cell_membrane_opening, cell_membrane_closing)
        nib_save(logicaland_seg_this.astype(np.uint16), '/home/cimda/Desktop/logicaland.nii.gz')

        cell_membrane_whole = ndimage.binary_closing(logicaland_seg_this, structure=structure_this)
        nib_save(cell_membrane_whole.astype(np.uint16), '/home/cimda/Desktop/finaledge.nii.gz')

    structure_this = ball(2)
    # how_far_dilation_erosion = 2  # better would make edge cell wrongly eat neighboring cells's place but coud be against the background eating
    # embryo_edge_whole_ero=np.logical_xor(ndimage.binary_erosion(cell_membrane_whole,iterations=how_far_dilation_erosion),cell_membrane_whole)
    # I HAVE TRY THOUSAND OF TIMES, EROSION DONNOT WORK.
    embryo_edge_whole_dia = np.logical_xor(
        ndimage.binary_dilation(cell_membrane_whole, structure=structure_this),
        cell_membrane_whole)
    # embryo_edge_whole=np.logical_or(embryo_edge_whole_ero,embryo_edge_whole_dia)
    return embryo_edge_whole_dia


# def embryo_egg_edge_generation_timelapse(segmented_membrane_volumes,time_nearby_num=2):
#     # check is binary or not
#     is_binary_seg = len(np.unique(segmented_membrane_volumes)) == 2
#     closing
#     if is_binary_seg:
#         binary_seg_this=segmented_membrane_volumes
#         cell_membrane_whole = ndimage.binary_closing(binary_seg_this, iterations=16)
#     else:
#         # max_value_half = 256*0.6
#         for segmented_membrane_volume in segmented_membrane_volumes:
#         max_value_half = np.max(segmented_membrane_volume) *0.5
#         binary_seg_this = np.zeros(segmented_membrane_volume.shape)
#         binary_seg_this[segmented_membrane_volume > max_value_half] = 1
#
#         structure_this=ball(6)
#         # cell_membrane_whole = ndimage.binary_closing(binary_seg_this, iterations=16)
#         cell_membrane_whole = ndimage.binary_closing(binary_seg_this, structure=structure_this)
#
#
#     how_far_dilation_erosion = 2 # better would make edge cell wrongly eat neighboring cells's place but coud be against the background eating
#     # embryo_edge_whole_ero=np.logical_xor(ndimage.binary_erosion(cell_membrane_whole,iterations=how_far_dilation_erosion),cell_membrane_whole)
#     # I HAVE TRY THOUSAND OF TIMES, EROSION DONNOT WORK.
#     embryo_edge_whole_dia = np.logical_xor(ndimage.binary_dilation(cell_membrane_whole, iterations=how_far_dilation_erosion),
#                                        cell_membrane_whole)
#     # embryo_edge_whole=np.logical_or(embryo_edge_whole_ero,embryo_edge_whole_dia)
#     return embryo_edge_whole_dia

def egg_edge_enhancement_for_pesudo_data(pesudo_gt_raw_path, pesudo_gt_processed_path):
    parameters_list = []

    embryo_names = os.listdir(pesudo_gt_raw_path)
    for embryo_name in embryo_names:
        seg_cells_filenames = os.listdir(os.path.join(pesudo_gt_raw_path, embryo_name, 'SegCell'))
        # seg_membs_paths = os.listdir(os.path.join(pesudo_gt_raw_path, embryo_name, 'SegMemb'))

        for _, seg_cell_filename in enumerate(seg_cells_filenames):
            # tp_this=int(os.path.basename(seg_cell_filename).split('_')[1])
            # if tp_this>150:
            parameters_list.append([pesudo_gt_raw_path,pesudo_gt_processed_path,embryo_name,seg_cell_filename])


            # segment_membrane([embryo_name, file_name, embryo_mask])
    mp_cpu_num = min(len(parameters_list), int(mp.cpu_count() -6))
    print('all cpu process is ', mp.cpu_count(), 'we created ', mp_cpu_num)
    mpPool = mp.Pool(mp_cpu_num)
    for _ in tqdm(mpPool.imap_unordered(calculation_inner_outer_boundary, parameters_list), total=len(parameters_list),
                  desc="generating correct enhanced boundary mask {}, we created {}".format(str(mp.cpu_count()),
                                                                                           str(mp_cpu_num))):
        pass

def calculation_inner_outer_boundary(paras):
    pesudo_gt_raw_path=paras[0]
    pesudo_gt_processed_path=paras[1]
    embryo_name=paras[2]
    seg_cell_file_name=paras[3]

    seg_cell_arr = nib_load(os.path.join(pesudo_gt_raw_path, embryo_name, 'SegCell', seg_cell_file_name))

    seg_memb_real_erosion = np.zeros(seg_cell_arr.shape)

    print('working on ',seg_cell_file_name)
    for cell_idx in np.unique(seg_cell_arr)[1:]:
        this_cell_arr = (seg_cell_arr == cell_idx)
        this_cell_arr_erosion = ndimage.binary_erosion(this_cell_arr, iterations=1)
        seg_memb_real_erosion[this_cell_arr_erosion] = 1

    # nib_save(seg_memb_real_erosion, os.path.join(pesudo_gt_processed_path, 'SegMemb', '_'.join(
    #     os.path.basename(seg_cell_file_name).split('.')[0].split('_')[:2]) + '_segMemb_real_erosion.nii.gz'))

    binary_seg_cell = np.zeros(seg_cell_arr.shape)
    binary_seg_cell[seg_cell_arr != 0] = 1
    binary_seg_cell_dialation = ndimage.binary_dilation(binary_seg_cell, iterations=2)
    memb_inner_outer = np.logical_xor(binary_seg_cell_dialation, seg_memb_real_erosion)

    binary_seg_cell_closing = ndimage.binary_closing(binary_seg_cell, iterations=3)
    binary_dia = ndimage.binary_dilation(binary_seg_cell_closing, iterations=5)
    # binary_ero = ndimage.binary_erosion(binary_seg_cell_closing, iterations=1)
    egg_edge = np.logical_xor(binary_dia, binary_seg_cell_closing)

    # seg_memb = nib_load(os.path.join(pesudo_gt_raw_path,embryo_name,'SegMemb',seg_membs_paths[idx]))
    binary_seg_memb = np.zeros(binary_seg_cell.shape)
    binary_seg_memb[memb_inner_outer] = 1

    # nib_save(binary_seg_memb,os.path.join(pesudo_gt_processed_path, 'SegMembRaw',os.path.basename(seg_membs_paths[idx])))

    binary_seg_memb[egg_edge] = 1

    nib_save(binary_seg_memb, os.path.join(pesudo_gt_processed_path, 'EnhancedSegMemb', '_'.join(
        os.path.basename(seg_cell_file_name).split('.')[0].split('_')[:2]) + '_segMemb.nii.gz'))


if __name__ == "__main__":
    egg_edge_enhancement_for_pesudo_data(r'/home/cimda/INNERDisk1/ZELIN_MEMB_DATA/RunningDataset_pesudo_gt_raw',
                                         r'/home/cimda/INNERDisk1/ZELIN_MEMB_DATA/RunningDataset_pesudo_gt_processed')
