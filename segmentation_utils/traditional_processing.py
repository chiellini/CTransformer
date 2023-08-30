from scipy import ndimage
import numpy as np


def embryo_egg_edge_generation(segmented_membrane_volume):
    # check is binary or not
    is_binary_seg = len(np.unique(segmented_membrane_volume)) == 2
    if is_binary_seg:
        binary_seg_this=segmented_membrane_volume
        cell_membrane_whole = ndimage.binary_closing(binary_seg_this, iterations=16)
    else:
        max_value_half = np.max(segmented_membrane_volume) // 2
        binary_seg_this = np.zeros(segmented_membrane_volume.shape)
        binary_seg_this[segmented_membrane_volume > max_value_half] = 1
        cell_membrane_whole = ndimage.binary_closing(binary_seg_this, iterations=16)
    # embryo_edge_whole_ero=np.logical_xor(ndimage.binary_erosion(cell_membrane_whole,iterations=1),cell_membrane_whole)

    how_far_dilation = 7 # better would make edge cell wrongly eat neighboring cells's place but coud be against the background eating

    embryo_edge_whole = np.logical_xor(ndimage.binary_dilation(cell_membrane_whole, iterations=how_far_dilation),
                                       cell_membrane_whole)
    # embryo_edge_whole=np.logical_or(binary_seg_this,embryo_edge_whole)
    # embryo_edge_whole=np.logical_or(embryo_edge_whole_ero,embryo_edge_whole_dia)
    return embryo_edge_whole
