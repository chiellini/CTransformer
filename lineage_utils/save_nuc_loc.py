import pandas as pd
import os
from tqdm import tqdm
import pickle

from lineage_utils.lineage_tree import construct_celltree, read_cd_file


def save_the_morphological_and_nuc_location_file(name_dictionary_path, embryo_name, running_max_time,CD_file_root,stat_file_root,raw_z_resolution=92,z_resolution=214,three_d_resolution=0.18):

    label_name_dict = pd.read_csv(name_dictionary_path, index_col=0).to_dict()['0']
    name_label_dict = {value: key for key, value in label_name_dict.items()}

    # ----really important, ({raw image x}/{3D volume x}*{xy_resolution})-----------
    # volume_coefficient = ((512 / 256) * 0.09) ** 3
    # surface_coefficient = ((512 / 256) * 0.09) ** 2
    volume_coefficient=three_d_resolution
    surface_coefficient=three_d_resolution
    # ---------------------read cd file---------------------------------
    cd_file_path = os.path.join(CD_file_root, 'CD{}.csv'.format(embryo_name))
    # cd_file_all_dict = {}
    cd_file_dataframe=read_cd_file(cd_file_path)
    print('constructing cell tree for ', embryo_name)
    cell_tree, _ = construct_celltree(cd_file_path, running_max_time,name_dictionary_path)
    # ---------------------------------------------------------------
    for tp in tqdm(range(1, running_max_time + 1), desc='generating {} nucloc file'.format(embryo_name)):
        # cd_dict_this = {}
        no_repeat_record_list = []
        this_tp_cd_file_dataframe=cd_file_dataframe.loc[cd_file_dataframe['time']==tp]
        # for (cell_name_tem, tp_tem), values_tem in cd_file_all_dict.items():
        #     # print(type(tp_tem),type(tp))
        #     if str(tp) == tp_tem:
        #         cd_dict_this[cell_name_tem] = values_tem

        stat_path_this_embryo = os.path.join(stat_file_root, embryo_name)
        # read the cell volume pkl file
        with open(os.path.join(stat_path_this_embryo, '{}_{}_segCell_volume.txt'.format(embryo_name, str(tp).zfill(3))),
                  'rb') as handle:
            volume_dict = pickle.load(handle)
        # read the cell surface area pkl file
        with open(os.path.join(stat_path_this_embryo, '{}_{}_segCell_surface.txt'.format(embryo_name, str(tp).zfill(3))),
                  'rb') as handle:
            surface_dict = pickle.load(handle)
        # x y z is the size of the 3D volume, designed by you
        df_nucLoc = pd.DataFrame(
            columns=['nucleus_label', 'nucleus_name', 'x_256', 'y_256', 'z_{}'.format(z_resolution), 'volume', 'surface', 'note'])
        for index_tmp in this_tp_cd_file_dataframe.index:
            cell_name_=this_tp_cd_file_dataframe.loc[index_tmp]['cell']
            cell_label_ = name_label_dict[cell_name_]
            #             print(zxy_pos)
            if cell_label_ in volume_dict.keys():
                y = int(float(this_tp_cd_file_dataframe.loc[index_tmp]['x']) / 712 * 356)  # y is labelled as X in cd file
                x = int(float(this_tp_cd_file_dataframe.loc[index_tmp]['y']) / 512 * 256)  # x is labelled as Y in cd file
                z = z_resolution - int(float(this_tp_cd_file_dataframe.loc[index_tmp]['z']) / raw_z_resolution * z_resolution)

                df_nucLoc.loc[len(df_nucLoc.index)] = [cell_label_, cell_name_, x, y, z,
                                                       volume_dict[cell_label_] * volume_coefficient,
                                                       surface_dict[cell_label_] * surface_coefficient, None]
                continue
            # -------------deal with dividing or lost cellsssssssssssssss----------------------------
            cell_mother_node = cell_tree.parent(cell_name_)
            cell_mother_name_ = cell_mother_node.tag
            cell_mother_label_ = name_label_dict.get(cell_mother_name_, None)
            if cell_mother_label_ in volume_dict.keys() and cell_mother_label_ not in no_repeat_record_list:
                no_repeat_record_list.append(cell_mother_label_)

                children_list = cell_tree.children(cell_mother_name_)
                daughter_cell1 = children_list[0].tag
                daughter_cell2 = children_list[1].tag
                print('dividing ', embryo_name, tp, cell_mother_name_, daughter_cell1, daughter_cell2)

                cell_label1 = name_label_dict[daughter_cell1]
                cell_label2 = name_label_dict[daughter_cell2]

                zxy_pos1 = this_tp_cd_file_dataframe.loc[this_tp_cd_file_dataframe['cell']==daughter_cell1]
                zxy_pos2 = this_tp_cd_file_dataframe.loc[this_tp_cd_file_dataframe['cell']==daughter_cell2]

                #                 print(zxy_pos1,zxy_pos2)

                y1 = int(float(zxy_pos1['x']) / 712 * 356)  # labelled as X in cd file
                x1 = int(float(zxy_pos1['y']) / 512 * 256)  # labelled as Y in cd file
                z1 = z_resolution - int(float(zxy_pos1['z']) / raw_z_resolution * z_resolution)

                y2 = int(float(zxy_pos2['x']) / 712 * 356)  # labelled as X in cd file
                x2 = int(float(zxy_pos2['y']) / 512 * 256)  # labelled as Y in cd file
                z2 = z_resolution - int(float(zxy_pos2['z']) / raw_z_resolution * z_resolution)

                df_nucLoc.loc[len(df_nucLoc.index)] = [cell_mother_label_, cell_mother_name_, None, None, None,
                                                       volume_dict[cell_mother_label_] * volume_coefficient,
                                                       surface_dict[cell_mother_label_] * surface_coefficient, 'mother']
                df_nucLoc.loc[len(df_nucLoc.index)] = [cell_label1, daughter_cell1, x1, y1, z1, None, None,
                                                       'child of {}'.format(cell_mother_name_)]
                df_nucLoc.loc[len(df_nucLoc.index)] = [cell_label2, daughter_cell2, x2, y2, z2, None, None,
                                                       'child of {}'.format(cell_mother_name_)]
            elif cell_mother_label_ not in no_repeat_record_list:
                print('lost cell ', embryo_name, tp, cell_name_)
                y = int(float(zxy_pos[8]) / 712 * 356)  # labelled as X in cd file
                x = int(float(zxy_pos[9]) / 512 * 256)  # labelled as Y in cd file
                z = 214 - int(float(zxy_pos[7]) / 92 * 214)

                df_nucLoc.loc[len(df_nucLoc.index)] = [cell_label_, cell_name_, x, y, z,
                                                       None, None, 'lost']

        nucLoc_save_file_path = os.path.join(stat_data_path, 'NucLocFile', embryo_name,
                                             '{}_{}_nucLoc.csv'.format(embryo_name,
                                                                       str(tp).zfill(3)))
        df_nucLoc.to_csv(nucLoc_save_file_path, index=False)