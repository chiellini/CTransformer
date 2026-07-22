#!/usr/bin/env python3
"""
Run watershed cell instance segmentation directly on existing SegMemb outputs.
Bypasses the full pipeline to avoid tqdm/shell log redirection issues.
"""
import os, sys, glob, traceback
import numpy as np
from scipy import ndimage
from scipy.ndimage.morphology import distance_transform_edt, binary_closing
from skimage.morphology import h_maxima
from skimage.segmentation import watershed
from skimage import measure
from scipy.spatial import Delaunay
from scipy.stats import mode
from skimage.morphology import binary_opening
from pathlib import Path
import multiprocessing as mp
import nibabel as nib
from tqdm import tqdm

def nib_load(path):
    return nib.load(path).get_fdata()

def nib_save(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    nib.save(nib.Nifti1Image(data.astype(np.uint16), np.eye(4)), path)

def set_boundary_zero(pre_seg, boundary_width=16):
    opened_mask = binary_opening(pre_seg)
    pre_seg[opened_mask == 0] = 0
    seg_shape = pre_seg.shape
    boundary_width = max(1, int(boundary_width))
    boundary_mask = np.zeros_like(pre_seg, dtype=np.uint8)
    boundary_mask[0:boundary_width, :, :] = 1
    boundary_mask[:, 0:boundary_width, :] = 1
    boundary_mask[:, :, 0:boundary_width] = 1
    boundary_mask[seg_shape[0] - boundary_width:, :, :] = 1
    boundary_mask[:, seg_shape[1] - boundary_width:, :] = 1
    boundary_mask[:, :, seg_shape[2] - boundary_width:] = 1
    boundary_labels = np.unique(pre_seg[boundary_mask != 0])
    for boundary_label in boundary_labels:
        pre_seg[pre_seg == boundary_label] = 0
    return pre_seg

def all_points_inline(x0, x1):
    d = np.diff(np.array((x0, x1)), axis=0)[0]
    j = np.argmax(np.abs(d))
    D = d[j]
    aD = np.abs(D)
    return x0 + (np.outer(np.arange(aD + 1), d) + (aD >> 1)) // aD

def line_weight_integral(x0, x1, weight_volume):
    inline_points = all_points_inline(x0, x1).astype(np.uint16)
    points_num = inline_points.shape[0]
    line_weight = 0
    for i in range(points_num):
        point_weight = weight_volume[inline_points[i][0], inline_points[i][1], inline_points[i][2]]
        line_weight = line_weight + point_weight
    return line_weight

def construct_weighted_graph(bin_image, local_max_h=2):
    volume_shape = bin_image.shape
    bin_cell = ndimage.binary_opening(bin_image).astype(float)
    bin_memb = bin_cell == 0
    bin_cell_edt = distance_transform_edt(bin_cell)
    local_maxima_mask = h_maxima(bin_cell_edt, local_max_h)
    [maxima_x, maxima_y, maxima_z] = np.nonzero(local_maxima_mask)
    x0 = np.where(maxima_x == 0)[0]; x1 = np.where(maxima_x == volume_shape[0] - 1)[0]
    y0 = np.where(maxima_y == 0)[0]; y1 = np.where(maxima_y == volume_shape[1] - 1)[0]
    z0 = np.where(maxima_z == 0)[0]; z1 = np.where(maxima_z == volume_shape[2] - 1)[0]
    b_indx = np.concatenate((x0, y0, z0, x1, y1, z1), axis=None).tolist()
    point_list = np.stack((maxima_x, maxima_y, maxima_z), axis=1)
    tri_of_max = Delaunay(point_list)
    triangle_list = tri_of_max.simplices
    edge_list = []
    for i in range(triangle_list.shape[0]):
        for j in range(triangle_list.shape[1] - 1):
            edge_list.append([triangle_list[i][j - 1], triangle_list[i][j]])
        edge_list.append([triangle_list[i][j], triangle_list[i][0]])
    for i in range(len(b_indx)):
        for j in range(i, len(b_indx)):
            one_point, another_point = b_indx[i], b_indx[j]
            if ([one_point, another_point] in edge_list) or ([another_point, one_point] in edge_list):
                continue
            edge_list.append([one_point, another_point])
    weights_volume = bin_memb * 10000
    edge_weight_list = []
    for one_edge in edge_list:
        start_x0, end_x1 = point_list[one_edge[0]], point_list[one_edge[1]]
        if (one_edge[0] in b_indx) and (one_edge[1] in b_indx):
            edge_weight = 0
        elif (one_edge[0] in b_indx) or (one_edge[1] in b_indx):
            edge_weight = 100000
        else:
            edge_weight = line_weight_integral(start_x0, end_x1, weights_volume)
        edge_weight_list.append(edge_weight)
    return point_list.tolist(), edge_list, edge_weight_list

def instance_seg_one(segMemb_file_path, segCell_saving_path):
    embryo_name, tp = os.path.basename(segMemb_file_path).split("_")[:2]
    embryo_name_tp = f"{embryo_name}_{tp}"

    try:
        image0 = nib_load(segMemb_file_path)
        labels = np.unique(image0)
        threshold_tmp = 256 * 0.8
        if len(labels) != 2:
            image_tmp = np.zeros(image0.shape)
            image_tmp[image0 > threshold_tmp] = 1
        else:
            image_tmp = image0

        # Reorder axes to match original code's convention
        cell_bin_image = np.transpose(image_tmp, [2, 1, 0])
        cell_bin_image = (cell_bin_image == 0).astype(np.uint8)

        # Construct weighted graph
        point_list, edge_list, edge_weight_list = construct_weighted_graph(cell_bin_image, local_max_h=1)

        # Cluster edges
        valid_edge_list = [edge_list[i] for i in range(len(edge_weight_list)) if edge_weight_list[i] < 10]
        point_tomerge_list0 = []
        for one_edge in valid_edge_list:
            added_flag = 0
            p1, p2 = one_edge[0], one_edge[1]
            for i in range(len(point_tomerge_list0)):
                if (p1 in point_tomerge_list0[i]) or (p2 in point_tomerge_list0[i]):
                    point_tomerge_list0[i] = list(set().union([p1, p2], point_tomerge_list0[i]))
                    added_flag = 1
                    break
            if not added_flag:
                point_tomerge_list0.append([p1, p2])

        cluster_tem1 = point_tomerge_list0[:]
        cluster_tem2 = point_tomerge_list0[:]
        point_tomerge_list = []
        merged_cluster = []
        while len(cluster_tem1):
            cluster_in1 = cluster_tem1.pop()
            if cluster_in1 in merged_cluster:
                continue
            cluster_final = set(cluster_in1)
            for cluster_in2 in cluster_tem2:
                tem_final = set(cluster_final).intersection(cluster_in2)
                if len(tem_final):
                    merged_cluster.append(cluster_in2)
                    cluster_final = set().union(cluster_final, cluster_in2)
            point_tomerge_list.append(list(cluster_final))

        # Seeded watershed
        marker_volume0 = np.zeros_like(cell_bin_image, dtype=np.uint8)
        tem_point_list = np.transpose(np.array(point_list), [1, 0]).tolist()
        marker_volume0[tem_point_list[0], tem_point_list[1], tem_point_list[2]] = 1
        struc_el1 = np.ones((3, 3, 3), dtype=bool)
        marker_volume1 = ndimage.binary_dilation(marker_volume0, structure=struc_el1)
        marker_volume_1 = ndimage.label(marker_volume1)[0]

        memb_edt = distance_transform_edt(cell_bin_image > 0)
        memb_edt_reversed = memb_edt.max() - memb_edt
        watershed_seg = watershed(memb_edt_reversed, marker_volume_1.astype(np.uint16), watershed_line=True)

        # Merge over-segmented regions
        merged_seg = watershed_seg.copy()
        for one_merged_points in point_tomerge_list:
            first_point = point_list[one_merged_points[0]]
            one_label = watershed_seg[first_point[0], first_point[1], first_point[2]]
            for other_point in one_merged_points[1:]:
                pl = point_list[other_point]
                new_label = watershed_seg[pl[0], pl[1], pl[2]]
                merged_seg[watershed_seg == new_label] = one_label
            one_mask = merged_seg == one_label
            one_mask_closed = binary_closing(one_mask)
            merged_seg[one_mask_closed != 0] = one_label

        background_label = mode(merged_seg, axis=None)[0][0]
        merged_seg[merged_seg == background_label] = 0
        merged_seg = set_boundary_zero(merged_seg)

        save_name = os.path.join(segCell_saving_path, f"{embryo_name_tp}_segCell.nii.gz")
        nib_save(merged_seg.transpose([2, 1, 0]), save_name)
        return f"OK {embryo_name_tp}: {len(np.unique(merged_seg))-1} cells"

    except Exception as e:
        return f"FAIL {embryo_name_tp}: {e}\n{traceback.format_exc()}"

def main():
    output_path = Path("/media/cimda/6Cellimg1T/Datasets/Mouse_mTmG_RunDataset_Output/mTmGEmb")
    segmemb_dir = output_path / "SegMemb"
    segcell_dir = output_path / "SegCell"
    segcell_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(segmemb_dir.glob("*.nii.gz"))
    print(f"Found {len(files)} SegMemb files")

    # Run single-threaded for reliability
    n_ok, n_fail = 0, 0
    for f in tqdm(files, desc="Watershed SegMemb->SegCell"):
        result = instance_seg_one(str(f), str(segcell_dir))
        if result.startswith("OK"):
            n_ok += 1
            if n_ok <= 3:
                print(f"  {result}")
        else:
            n_fail += 1
            print(f"  {result}")

    print(f"\nDone: {n_ok} OK, {n_fail} FAIL")
    print(f"SegCell files: {len(list(segcell_dir.glob('*.nii.gz')))}")

    # Quick verify
    if n_ok > 0:
        sample_files = sorted(segcell_dir.glob("*.nii.gz"))
        for sf in [sample_files[0], sample_files[-1]]:
            vol = nib_load(str(sf))
            ncells = len(np.unique(vol)) - 1
            print(f"  {sf.name}: {vol.shape}, {ncells} cells")

if __name__ == "__main__":
    main()
