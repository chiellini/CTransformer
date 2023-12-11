from scipy import ndimage
import numpy as np
from skimage.morphology import ball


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
        structure_this = ball(3) # key !!!!!!! i think 5 is better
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
        logicaland_seg_this=np.logical_and(cell_membrane_opening, cell_membrane_closing)
        nib_save(logicaland_seg_this.astype(np.uint16), '/home/cimda/Desktop/logicaland.nii.gz')

        cell_membrane_whole = ndimage.binary_closing(logicaland_seg_this,structure=structure_this)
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
