import glob
import os.path
import numpy as np
import pandas as pd
from scipy import ndimage

from skimage.morphology import ball
from skimage.segmentation import watershed
from tqdm import tqdm

import multiprocessing as mp

from lineage_gui_utils.lineage_tree import read_cd_file
from utils.data_io import nib_load, nib_save

def merge_seg_memb():
    embryo_names = ['191108plc1p1', '200109plc1p1']
    tp_tem = 205
    membrane_root = r'/home/cimda/INNERDisk1/ZELIN_MEMB_DATA/RunningDataset'
    for embryo_name in embryo_names:
        for tp_this in range(1, tp_tem + 1):
            merging_segmemb_this = glob.glob(os.path.join(membrane_root, embryo_name, 'SegMemb',
                                                          '{}_{}*.nii.gz'.format(embryo_name, str(tp_this).zfill(3))))
            merged_segmemb = nib_load(merging_segmemb_this[0])
            for image_path_temm in merging_segmemb_this[1:]:
                image_this_tem = nib_load(image_path_temm)
                merged_segmemb += image_this_tem
            saving_merged_segmemb = os.path.join(membrane_root, embryo_name, 'MergedSegMemb',
                                                 '{}_{}_segMemb.nii.gz'.format(embryo_name, str(tp_this).zfill(3)))
            nib_save((merged_segmemb // 3).astype(np.int16), saving_merged_segmemb)

def generate_seg_cell_for_apoptotic_cells():

    membrane_root = r'/home/cimda/INNERDisk1/ZELIN_MEMB_DATA/RunningDataset'

    cell_fate_dictionary = r'/home/cimda/INNERDisk1/ZELIN_MEMB_DATA/CMap CSahepr 34 packed membrane nucleus/CellFate.xls'
    name_dictionary_path = r'/home/cimda/zelinli/CellAppData/name_dictionary.csv'
    label_name_dict = pd.read_csv(name_dictionary_path, index_col=0).to_dict()['0']
    name_label_dict = {value: key for key, value in label_name_dict.items()}

    cell_fate = pd.read_excel(cell_fate_dictionary, names=["Cell", "Fate"], converters={"Cell": str, "Fate": str},
                              header=None)
    cell_fate = cell_fate.map(lambda x: x[:-1])
    cell2fate = dict(zip(cell_fate.Cell, cell_fate.Fate))

    out_size=(256,356,214)
    zoom_ratio_xy=0.5
    zoom_ratio_z=0.42/0.09*0.5
    embryo_names = ['191108plc1p1', '200109plc1p1']
    tp_list = [205,205]

    parameters = []
    for emb_idx, embryo_name in enumerate(embryo_names):
        tp_max_this=tp_list[emb_idx]
        cd_file_path=os.path.join(r'/home/cimda/Desktop/CD_files_tem_2_apoptotic_cells','CD{}.csv'.format(embryo_name))

        pd_lineage=read_cd_file(cd_file_path)
        for tp_this in range(1,tp_max_this+1):
            parameters.append([pd_lineage, embryo_name,tp_this,cell2fate,out_size,zoom_ratio_xy,zoom_ratio_z,membrane_root,name_label_dict])

    mp_cpu_num = min(len(parameters), int(mp.cpu_count() / 2))
    print('all cpu process is ', mp.cpu_count(), 'we created ', mp_cpu_num)
    mpPool = mp.Pool(mp_cpu_num)
    for _ in tqdm(mpPool.imap_unordered(multiple_run_apoptotic_seg, parameters), total=len(parameters),
                  desc="{} membrane --> cell, all cpu process is {}, we created {}".format('validating embryo',
                                                                                           str(mp.cpu_count()),
                                                                                           str(mp_cpu_num))):
        pass

def multiple_run_apoptotic_seg(para):
    pd_lineage=para[0]
    embryo_name=para[1]
    tp_this=para[2]
    cell2fate=para[3]
    out_size=para[4]
    zoom_ratio_xy=para[5]
    zoom_ratio_z=para[6]
    membrane_root=para[7]
    name_label_dict=para[8]

    tp_lineage = pd_lineage[pd_lineage["time"] == tp_this]
    tp_lineage['fate']=tp_lineage['cell'].map(lambda x: cell2fate[x])
    tp_lineage.loc[:, "x"] = (tp_lineage["x"] * zoom_ratio_xy)
    tp_lineage.loc[:, "y"] = (np.floor(tp_lineage["y"] * zoom_ratio_xy))
    # tp_lineage.loc[:, "z"] = np.floor(tp_lineage["z"] * (zoom_ratio[2] / dif_res)).astype(np.int16)

    tp_lineage.loc[:, "z"] = (out_size[2] - np.floor(tp_lineage["z"] * zoom_ratio_z))

    tp_lineage=tp_lineage.astype({'x':int,'y':int,'z':int})

    tp_lineage_dead=tp_lineage[tp_lineage['fate']=='Death']
    tp_lineage_not_dead=tp_lineage[tp_lineage['fate']!='Death']

    # !!!! x <--> y !!!!!!!
    nuc_not_dead_dict = dict(
        zip(tp_lineage_not_dead["cell"], zip(tp_lineage_not_dead["y"].values, tp_lineage_not_dead["x"].values, tp_lineage_not_dead["z"].values)))
    not_dead_labels = [name_label_dict[name] for name in list(nuc_not_dead_dict.keys())]
    not_dead_cell_locs = list(nuc_not_dead_dict.values())
    not_dead_cell_nuclei = np.zeros(out_size, dtype=np.int16)
    # print(not_dead_labels,tuple(zip(*not_dead_cell_locs)))
    not_dead_cell_nuclei[tuple(zip(*not_dead_cell_locs))] = not_dead_labels
    nucleus_marker_footprint = ball(3 - int(int(tp_this) / 100))
    not_dead_cell_nuclei = ndimage.grey_dilation(not_dead_cell_nuclei, footprint=nucleus_marker_footprint)
    # add background seeds
    not_dead_cell_nuclei[0:6, :, :] = 10000
    not_dead_cell_nuclei[:, 0:6, :] = 10000
    not_dead_cell_nuclei[:, :, 0:6] = 10000
    not_dead_cell_nuclei[-7:-1, :, ] = 10000
    not_dead_cell_nuclei[:, -7:-1, :] = 10000
    not_dead_cell_nuclei[:, :, -7:-1] = 10000

    saving_merged_segmemb = os.path.join(membrane_root, embryo_name, 'MergedSegMemb',
                                         '{}_{}_segMemb.nii.gz'.format(embryo_name, str(tp_this).zfill(3)))
    seg_memb_edt=nib_load(saving_merged_segmemb)
    seg_memb_edt[0:8, :, :] = 0
    seg_memb_edt[:, 0:8, :] = 0
    seg_memb_edt[:, :, 0:8] = 0
    seg_memb_edt[-9:-1, :, :] = 0
    seg_memb_edt[:, -9:-1, :] = 0
    seg_memb_edt[:, :, -9:-1] = 0

    watershed_seg = watershed(seg_memb_edt, not_dead_cell_nuclei.astype(np.uint16), watershed_line=True)
    #  set background label as zero
    watershed_seg[watershed_seg == 10000] = 0
    saving_path = os.path.join(membrane_root, embryo_name, 'NoApoptoticSegCell',
                               "{}_{}_segCell.nii.gz".format(embryo_name, str(tp_this).zfill(3)))
    nib_save(watershed_seg.astype(np.uint16), saving_path)

    if len(tp_lineage_dead)>0:
        nuc_dead_dict = dict(
            zip(tp_lineage_dead["cell"], zip(tp_lineage_dead["y"].values, tp_lineage_dead["x"].values,
                                             tp_lineage_dead["z"].values)))
        dead_labels = [name_label_dict[name] for name in list(nuc_dead_dict.keys())]
        dead_cell_locs = list(nuc_dead_dict.values())
        dead_cell_nuclei = np.zeros(out_size, dtype=np.int16)
        dead_cell_nuclei[tuple(zip(*dead_cell_locs))] = dead_labels
        nucleus_marker_footprint = ball(3)
        dead_cell_nuclei = ndimage.grey_dilation(dead_cell_nuclei,
                                                            footprint=nucleus_marker_footprint)
        for dead_cell_label in np.unique(dead_cell_nuclei)[1:]:
            watershed_seg[dead_cell_nuclei==dead_cell_label]=dead_cell_label
    saving_path = os.path.join(membrane_root, embryo_name, 'ApoptoticSegCell',  "{}_{}_segCell.nii.gz".format(embryo_name, str(tp_this).zfill(3)))
    nib_save(watershed_seg.astype(np.uint16), saving_path)
    print('Finished: ', embryo_name,tp_this, 'segMemb ---> segCell !')

if __name__ == '__main__':
    generate_seg_cell_for_apoptotic_cells()



