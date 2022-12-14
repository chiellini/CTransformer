'''
Preprocess for fast data reading
'''
#  Import dependency library
import os
import glob
from tqdm import tqdm
from pickle import dump as pkl_dump
import nibabel as nib
import numpy as np
from scipy.spatial import KDTree


#  import user defined library
# from utils.data_io import nib_load, normalize3d, pkl_save


def nii_to_pkl(embryo_path, is_nuc_labelled=True, is_mem_labelled=True, max_time=None):
    #  build pkl folder
    pkl_folder = os.path.join(embryo_path, "PklFile")
    if not os.path.isdir(pkl_folder):
        os.makedirs(pkl_folder)
    #  get data list
    raw_memb_list = sorted(glob.glob(os.path.join(embryo_path, "RawMemb", "*.gz")))[:max_time]
    raw_nuc_list = sorted(glob.glob(os.path.join(embryo_path, "RawNuc", "*.gz")))[:max_time]

    # -------todo:---------no nuc at semi-supervised learning----going to do----
    if is_mem_labelled and is_nuc_labelled:  # mem labelled must nuclablled
        seg_memb_list = glob.glob(os.path.join(embryo_path, "SegMemb", "*.gz"))
        seg_cell_list = glob.glob(os.path.join(embryo_path, "SegCell", "*.gz"))
        seg_nuc_list = sorted(glob.glob(os.path.join(embryo_path, "SegNuc", "*.gz")))[:max_time]
    elif is_nuc_labelled:
        seg_nuc_list = sorted(glob.glob(os.path.join(embryo_path, "SegNuc", "*.gz")))[:max_time]

    #  read nii and save data as pkl
    for i, raw_memb_file in enumerate(tqdm(raw_memb_list, desc="saving" + embryo_path)):
        base_name = os.path.basename(raw_memb_file).split("_")
        base_name = base_name[0] + "_" + base_name[1]
        raw_memb = nib.load(raw_memb_file).get_data()  #
        raw_nuc = nib.load(raw_nuc_list[i]).get_data() if len(raw_nuc_list) > 0 else None

        pickle_file = os.path.join(pkl_folder, base_name + '.pkl')

        if is_mem_labelled and is_nuc_labelled:
            seg_memb = nib.load(seg_memb_list[i]).get_data()
            seg_cell = nib.load(seg_cell_list[i]).get_data()
            seg_nuc = nib.load(seg_nuc_list[i]).get_data() if len(raw_nuc_list) > 0 else None
            nuc_distance = generate_pixel_distance_to_nuc(seg_nuc)
            with open(pickle_file, 'wb') as fp:
                pkl_dump(dict(raw_memb=raw_memb, raw_nuc=raw_nuc, nuc_distance=nuc_distance,
                              seg_nuc=seg_nuc,seg_memb=seg_memb, seg_cell=seg_cell), fp)
        elif is_nuc_labelled:
            seg_nuc = nib.load(seg_nuc_list[i]).get_data() if len(raw_nuc_list) > 0 else None
            with open(pickle_file, 'wb') as fp:
                pkl_dump(dict(raw_memb=raw_memb, raw_nuc=raw_nuc, seg_nuc=seg_nuc), fp)
        else:
            with open(pickle_file, 'wb') as fp:
                pkl_dump(dict(raw_memb=raw_memb, raw_nuc=raw_nuc), fp)


def generate_pixel_distance_to_nuc(seg_nuc):
    tmp_arr1 = np.where(seg_nuc)
    tmp_arr2 = np.dstack((tmp_arr1[0], tmp_arr1[1], tmp_arr1[2]))
    data = tmp_arr2.reshape(tmp_arr2.shape[1:])
    # print(data)
    kdtree = KDTree(data)
    pixel_distance_volume = np.zeros(seg_nuc.shape)
    print('generating pixel distance to nearest 3 nuclei, shape is: ',pixel_distance_volume.shape)
    for xinput in tqdm(range(seg_nuc.shape[0]),desc='working on'):
        for yinput in range(seg_nuc.shape[1]):
            for zinput in range(seg_nuc.shape[2]):
                distances,_=kdtree.query([xinput, yinput, zinput], 3)
                pixel_distance_volume[xinput,yinput,zinput]=np.average(distances)
    print(pixel_distance_volume)
    return pixel_distance_volume



def data_pkl_loader(pkl_attributes, embryo_names=None, max_times=None):
    #  get embryo list
    root, is_nuc_labelled, is_mem_labelled = pkl_attributes["root"], pkl_attributes['is_nuc_labelled'], pkl_attributes[
        "is_mem_labelled"]
    # if embryo_names is None:
    #     embryo_names = [name for name in os.listdir(root) if os.listdir(os.path.join(root, name))]
    for i_embryo, embryo_name in enumerate(embryo_names):
        nii_to_pkl(os.path.join(root, embryo_name), is_nuc_labelled, is_mem_labelled, max_times[i_embryo])


if __name__ == "__main__":
    # embryo_names = ["191108plc1p1", "200109plc1p1", "200113plc1p2", "200113plc1p3", "200322plc1p2", "200323plc1p1", "200326plc1p3", "200326plc1p4"]
    # max_times = [205, 205, 255, 195, 195, 185, 220, 195]
    embryo_names = ["170614plc1p1", "170704plc1p1"]
    max_times = [150, 150]
    # doit(train_folder, embryo_names)
    # dataset folder
    # train_folder = dict(root="dataset/train", has_label=True)
    test_folder = dict(root="/home/jeff/ProjectCode/CellAtlas/DataSource/mem_labelled", is_nuc_labelled=True, is_mem_labelled=True)
    data_pkl_loader(test_folder, embryo_names, max_times=max_times)
