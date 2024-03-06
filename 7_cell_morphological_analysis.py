import os.path
from glob import glob
import numpy as np
from scipy import ndimage

from utils.data_io import nib_load


def calculate_cell_surface_and_contact_points(embryo_name_tp_path, is_debug=False):
    embryo_name,time_point=os.path.basename(embryo_name_tp_path).split('_')[:2]

    if embryo_name_tp_path is None:
        raise Exception("Sorry, no path_embryo given!")

    # ------------------------calculate surface points using dialation for each cell --------------------
    frame_this_embryo = str(time_point).zfill(3)
    file_name = embryo_name + '_' + frame_this_embryo + '_segCell.nii.gz'

    segmented_arr = nib_load(embryo_name_tp_path).astype(int)
        # .transpose([2, 1, 0])

    # -----!!!!!!!!get cell edge boundary!!!!--------------
    cell_bone_mask=np.zeros(segmented_arr.shape)
    for cell_idx in np.unique(segmented_arr)[1:]:
        this_cell_arr = (segmented_arr == cell_idx)
        this_cell_arr_dialation = ndimage.binary_dilation(this_cell_arr, iterations=1)
        cell_bone_mask[np.logical_xor(this_cell_arr_dialation,this_cell_arr)] = 1
    # cell_mask = volume != 0
    # boundary_mask = (cell_mask == 0) & ndimage.binary_dilation(cell_mask)
    [x_bound, y_bound, z_bound] = np.nonzero(cell_bone_mask)
    boundary_elements = []

    # find boundar/points between cells
    for (x, y, z) in zip(x_bound, y_bound, z_bound):
        neighbors = segmented_arr[np.ix_(range(x - 1, x + 2), range(y - 1, y + 2), range(z - 1, z + 2))]
        neighbor_labels = list(np.unique(neighbors))
        neighbor_labels.remove(0)
        if len(neighbor_labels) == 2:  # contact between two cells
            boundary_elements.append(neighbor_labels)
    # cell contact pairs
    cell_contact_pairs = list(np.unique(np.array(boundary_elements), axis=0))
    cell_contact_pair_renew = []
    contact_points_dict = {}
    contact_area_dict = {}

    for (label1, label2) in cell_contact_pairs:
        contact_mask = np.logical_and(ndimage.binary_dilation(segmented_arr == label1),
                                      ndimage.binary_dilation(segmented_arr == label2))
        contact_mask = np.logical_and(contact_mask, cell_bone_mask)
        if contact_mask.sum() > 2:

            cell_contact_pair_renew.append((label1, label2))
            str_key = str(label1) + '_' + str(label2)
            contact_area_dict[str_key] = 0

            point_position_x, point_position_y, point_position_z = np.where(contact_mask == True)

            contact_points_list = []
            for i in range(len(point_position_x)):
                contact_points_list.append([point_position_x[i], point_position_y[i], point_position_z[i]])
            # print(str_key)
            contact_points_dict[str_key] = contact_points_list

    cell_list=np.unique(segmented_arr)
    volume_dict = {}
    surface_dict = {}
    contact_dict = {}

    weight_surface = 1.1031
    count_ratio_tmp = []
    for cell_key in cell_list:
        if cell_key != 0:
            this_cell_mask = np.logical_xor(ndimage.binary_dilation(segmented_arr == cell_key), (segmented_arr == cell_key))
            # if is_debug:
            #     print('-------',cell_key,'---------')
            #     print('surface num',(cell_mask==1).sum())
            #     print('inside sum',(volume == cell_key).sum())
            volume_dict[cell_key] = (segmented_arr == cell_key).sum()
            surface_dict[cell_key] = this_cell_mask.sum() * weight_surface  # 1.2031... is derived by other papers
            irregularity = surface_dict[cell_key] ** (1 / 2) / volume_dict[cell_key] ** (1 / 3)
            if is_debug:
                print('irregularity   ', irregularity)
            if irregularity < 2.199085:
                print('impossible small surface', time_point, cell_key)
            for (cell1, cell2) in cell_contact_pair_renew:
                idx = str(cell1) + '_' + str(cell2)
                # idx_test=
                if cell_key not in (cell1, cell2) or idx in contact_dict.keys():
                    continue
                # --------------------contact-----------------------------------------
                contact_dict[idx] = len(contact_points_dict[idx]) * weight_surface


    # ------------saving volume surface and contact file for an embryo------------
    else:
        path_tmp = os.path.join(stat_data_path, embryo_name)
        if not os.path.exists(path_tmp):
            os.mkdir(path_tmp)
        with open(os.path.join(path_tmp, file_name.split('.')[0] + '_volume.txt'), 'wb+') as handle:
            pickle.dump(volume_dict, handle, protocol=4)
        with open(os.path.join(path_tmp, file_name.split('.')[0] + '_surface.txt'), 'wb+') as handle:
            pickle.dump(surface_dict, handle, protocol=4)
        with open(os.path.join(path_tmp, file_name.split('.')[0] + '_contact.txt'), 'wb+') as handle:
            pickle.dump(contact_dict, handle, protocol=4)

    # -------------------------------------------------------------------------------------------------------

if __name__ == '__main__':

    embryo_names = ['170704plc1p1','200113plc1p2']
    # ['170704plc1p1', '170614plc1p1',
    #             '190314plc1p3', '181210plc1p3', '181210plc1p1', '181210plc1p2',
    #             '200309plc1p1', '200309plc1p2', '200309plc1p3', '200311plc1p1', '200311plc1p3', '200312plc1p2',
    #             '200314plc1p1', '200314plc1p2', '200314plc1p3', '200315plc1p2', '200315plc1p3', '200316plc1p1',
    #             '200316plc1p2', '200316plc1p3', '191022plc1pop1ip1', '191022plc1pop1ip2',
    #
    #             '191108plc1p1', '200109plc1p1', '200113plc1p2', '200113plc1p3', '200322plc1p2', '200323plc1p1',
    #             '200326plc1p3', '200326plc1p4',
    #             '200122plc1lag1ip1', '200122plc1lag1ip2', '200117plc1pop1ip2', '200117plc1pop1ip3']
    cell_identity_assigned_path = r'/home/cimda/INNERDisk1/ZELIN_MEMB_DATA/CTransformer_cellular_map'
    annotated_root_path = r'/home/cimda/INNERDisk1/ZELIN_MEMB_DATA/CMap CSahepr 34 packed membrane nucleus'
    name_dictionary_path = r'/home/cimda/INNERDisk1/ZELIN_MEMB_DATA/CMap CSahepr 34 packed membrane nucleus/name_dictionary_TUNETr.csv'
    cell_fate_dictionary = r'/home/cimda/INNERDisk1/ZELIN_MEMB_DATA/CMap CSahepr 34 packed membrane nucleus/CellFate.xls'

    output_saving_path = os.path.join(cell_identity_assigned_path,'Statistics')

    # reading cell fate, first arrange other cells then apoptotic cells
    # =========================
    # read cell fate
    # =========================
    cell_fate = pd.read_excel(cell_fate_dictionary, names=["Cell", "Fate"], converters={"Cell": str, "Fate": str},
                              header=None)
    cell_fate = cell_fate.map(lambda x: x[:-1])
    cell2fate = dict(zip(cell_fate.Cell, cell_fate.Fate))

    label_name_dict = pd.read_csv(name_dictionary_path, index_col=0).to_dict()['0']
    # name_label_dict = {value: key for key, value in label_name_dict.items()}

    # mapping_dict = {}

    for embryo_name in embryo_names:
        segmented_cell_paths = sorted(glob(os.path.join(cell_identity_assigned_path, embryo_name, '*.nii.gz')),
                                      reverse=True)

        max_time = len(segmented_cell_paths)
        ace_file = os.path.join(annotated_root_path,embryo_name,"CD" + embryo_name + ".csv")  # pixel x y z
        cell_tree_embryo = construct_celltree(ace_file, max_time,name_dictionary_path)

        # file_names = glob(
        #     os.path.join(integrated_args.output_data_path, sub_embryo_folder, 'SegMemb', '*segMemb.nii.gz'))
        # saving_segCell_path = os.path.join(integrated_args.output_data_path, sub_embryo_folder, 'SegCell')
        # file_names=file_names+file_names_this

        # ========================================================================
        # embryo_egg_edge = None
        parameters = []
        for segmented_cell_file in segmented_cell_paths:
            # parameters.append([embryo_name, file_name, embryo_average_mask, args.is_nuc_labelled,args.get('mem_edt_threshold', None),args.predict_data_path])
            parameters.append([segmented_cell_file,cell_tree_embryo,annotated_root_path,embryo_name,cell2fate,label_name_dict,output_saving_path])

            # segment_membrane([embryo_name, file_name, embryo_mask])
        mp_cpu_num = min(len(parameters), max(mp.cpu_count() // 2,mp.cpu_count()-10))
        # mp_cpu_num = min(len(parameters), 1)

        print('all cpu process is ', mp.cpu_count(), 'we created ', mp_cpu_num)
        mpPool = mp.Pool(mp_cpu_num)
        for _ in tqdm(mpPool.imap_unordered(running_reassign_cellular_map, parameters), total=len(parameters),
                      desc="{} membrane --> cell, all cpu process is {}, we created {}".format('assign cell label embryo',
                                                                                               str(mp.cpu_count()),
                                                                                               str(mp_cpu_num))):
            pass