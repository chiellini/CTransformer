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
import multiprocessing as mp


#  import user defined library
# from utils.data_io import nib_load, normalize3d, pkl_save


def nii_to_pkl(embryo_path, is_nuc_labelled=True, is_calculating_pixel_to_nuc=True,is_mem_labelled=True, max_time=None):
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
        assert len(raw_nuc_list) > 0
        seg_nuc_list = sorted(glob.glob(os.path.join(embryo_path, "SegNuc", "*.gz")))[:max_time]
    elif is_nuc_labelled:
        seg_nuc_list = sorted(glob.glob(os.path.join(embryo_path, "SegNuc", "*.gz")))[:max_time]

    configs=[]
    mpPool=mp.Pool(mp.cpu_count()-1)
    print('cpu count number ', mp.cpu_count())

    #  read nii and save data as pkl
    for i, raw_memb_file in enumerate(raw_memb_list):
        base_name = os.path.basename(raw_memb_file).split("_")
        base_name = base_name[0] + "_" + base_name[1]
        raw_memb = nib.load(raw_memb_file).get_data()  #
        raw_nuc = nib.load(raw_nuc_list[i]).get_data() if len(raw_nuc_list) > 0 else None

        pickle_file_path = os.path.join(pkl_folder, base_name + '.pkl')

        config_this={}
        config_this['raw_memb']=raw_memb
        config_this['raw_nuc']=raw_nuc
        if is_mem_labelled:
            config_this['seg_memb_path']=seg_memb_list[i]
            config_this['seg_cell_path']=seg_cell_list[i]
        if is_nuc_labelled:
            config_this['seg_nuc_path']=seg_nuc_list[i]
        config_this['pickle_file_path']=pickle_file_path
        config_this['is_mem_labelled']=is_mem_labelled
        config_this['is_nuc_labelled']=is_nuc_labelled
        config_this['is_calculating_pixel_to_nuc']=is_calculating_pixel_to_nuc
        configs.append(config_this.copy())

    for idx_,_ in enumerate(tqdm(mpPool.imap_unordered(converting_pkl,configs),total=len(raw_memb_list),desc='multiple processing nii to pkl')):
        pass
        #
        # print('working on ', base_name)
        # mpPool.imap_unordered(,config_this)


def converting_pkl(config_this):
    # print('working on ',config_this['seg_memb_path'],config_this['pickle_file_path'],config_this['is_mem_labelled'],config_this['is_nuc_labelled'],config_this['is_calculating_pixel_to_nuc'])
    if config_this['is_mem_labelled'] and config_this['is_nuc_labelled'] and config_this['is_calculating_pixel_to_nuc']:
        seg_memb = nib.load(config_this['seg_memb_path']).get_data()
        seg_cell = nib.load(config_this['seg_cell_path']).get_data()
        seg_nuc = nib.load(config_this['seg_nuc_path']).get_data()
        nuc_distance = generate_pixel_distance_to_nuc(seg_nuc)
        with open(config_this['pickle_file_path'], 'wb') as fp:
            pkl_dump(dict(raw_memb=config_this['raw_memb'], raw_nuc=config_this['raw_nuc'], nuc_distance=nuc_distance,
                          seg_nuc=seg_nuc, seg_memb=seg_memb, seg_cell=seg_cell), fp)
    elif not config_this['is_mem_labelled'] and config_this['is_nuc_labelled'] and config_this['is_calculating_pixel_to_nuc']:
        # seg_cell = nib.load(config_this['seg_cell_path']).get_data()
        seg_nuc = nib.load(config_this['seg_nuc_path']).get_data()
        nuc_distance = generate_pixel_distance_to_nuc(seg_nuc)
        with open(config_this['pickle_file_path'], 'wb') as fp:
            pkl_dump(dict(raw_memb=config_this['raw_memb'], raw_nuc=config_this['raw_nuc'], nuc_distance=nuc_distance,
                          seg_nuc=seg_nuc), fp)
    elif config_this['is_mem_labelled'] and config_this['is_nuc_labelled'] and not config_this['is_calculating_pixel_to_nuc']:
        seg_memb = nib.load(config_this['seg_memb_path']).get_data()
        seg_cell = nib.load(config_this['seg_cell_path']).get_data()
        seg_nuc = nib.load(config_this['seg_nuc_path']).get_data()
        with open(config_this['pickle_file_path'], 'wb') as fp:
            pkl_dump(dict(raw_memb=config_this['raw_memb'], raw_nuc=config_this['raw_nuc'],
                          seg_nuc=seg_nuc, seg_memb=seg_memb, seg_cell=seg_cell), fp)
    elif config_this['is_nuc_labelled'] and not config_this['is_calculating_pixel_to_nuc'] : # no labelled membrane
        seg_nuc = nib.load(config_this['seg_nuc_path']).get_data()
        with open(config_this['pickle_file_path'], 'wb') as fp:
            pkl_dump(dict(raw_memb=config_this['raw_memb'], raw_nuc=config_this['raw_nuc'], seg_nuc=seg_nuc), fp)
    else: # neither labelled nuc and membrane
        with open(config_this['pickle_file_path'], 'wb') as fp:
            pkl_dump(dict(raw_memb=config_this['raw_memb'], raw_nuc=config_this['raw_nuc']), fp)

def generate_pixel_distance_to_nuc(seg_nuc):
    tmp_arr1 = np.where(seg_nuc)
    tmp_arr2 = np.dstack((tmp_arr1[0], tmp_arr1[1], tmp_arr1[2]))
    data = tmp_arr2.reshape(tmp_arr2.shape[1:])
    # print(data)
    kdtree = KDTree(data)
    pixel_distance_volume = np.zeros(seg_nuc.shape)
    print('generating pixel distance to nearest 3 nuclei, shape is: ',pixel_distance_volume.shape)
    for xinput in range(seg_nuc.shape[0]):
        for yinput in range(seg_nuc.shape[1]):
            for zinput in range(seg_nuc.shape[2]):
                distances,_=kdtree.query([xinput, yinput, zinput], 3)
                pixel_distance_volume[xinput,yinput,zinput]=np.average(distances)
    print(pixel_distance_volume)
    return pixel_distance_volume



def data_pkl_loader(pkl_attributes, embryo_names=None, max_times=None):
    #  get embryo list
    root, is_nuc_labelled, is_mem_labelled,is_calculating_pixel_to_nuc= pkl_attributes["root"], pkl_attributes['is_nuc_labelled'], \
                                                                        pkl_attributes["is_mem_labelled"],pkl_attributes['is_calculating_pixel_to_nuc']
    # if embryo_names is None:
    #     embryo_names = [name for name in os.listdir(root) if os.listdir(os.path.join(root, name))]
    for i_embryo, embryo_name in enumerate(embryo_names):
        nii_to_pkl(os.path.join(root, embryo_name), is_nuc_labelled, is_calculating_pixel_to_nuc,is_mem_labelled, max_times[i_embryo])


if __name__ == "__main__":
    # # ------------------saving nii.gz to a pkl file--------------------------------------------------------
    # # embryo_names = ["191108plc1p1", "200109plc1p1", "200113plc1p2", "200113plc1p3", "200322plc1p2", "200323plc1p1", "200326plc1p3", "200326plc1p4"]
    # # max_times = [205, 205, 255, 195, 195, 185, 220, 195]
    # embryo_names = ["170614plc1p1", "170704plc1p1"]
    # max_times = [150, 150]
    # # dataset folder
    # # save the mem labelled data to disk because of maybe i need to take it home
    # test_folder = dict(root=r"F:\DataSource\mem_labelled", is_nuc_labelled=True, is_mem_labelled=True,is_calculating_pixel_to_nuc=True)
    # data_pkl_loader(test_folder, embryo_names, max_times=max_times)
    # # ----------------------------------------------------------------------------------------------------

    embryo_names = ["221017plc1p2"]
    max_times = [240]
    # dataset folder
    # save the mem labelled data to disk because of maybe i need to take it home
    pkl_params = dict(root=r"D:\ProjectData\AllDataPacked", is_nuc_labelled=True, is_mem_labelled=False, is_calculating_pixel_to_nuc=True)
    data_pkl_loader(pkl_params, embryo_names, max_times=max_times)