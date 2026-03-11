import os.path
import argparse
# import time
# from glob import glob
# import numpy as np
# from scipy import ndimage
# import pickle
# from tqdm import tqdm
# import multiprocessing as mp
import pandas as pd

from lineage_gui_utils.generate_gui import generate_cell_wise_gui_data, generate_fate_wise_from_cell_wise_gui_data
# from lineage_gui_utils.save_nuc_loc import save_the_morphological_and_nuc_location_file
from utils.data_io import move_file


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.strip().lower()
    if value in ('true', '1', 'yes', 'y'):
        return True
    if value in ('false', '0', 'no', 'n'):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


if __name__ == '__main__':
    arg_parser = argparse.ArgumentParser(description="Generate GUI-ready data (cell-wise/fate-wise).")
    arg_parser.add_argument('--is_generate_cell_wise_gui_data', type=str2bool, default=False)
    arg_parser.add_argument('--is_generate_fate_wise_gui_data', type=str2bool, default=True)
    arg_parser.add_argument('--embryo_names', type=str, default='200113plc1p2',
                            help='Comma-separated embryo names.')
    arg_parser.add_argument('--cell_identity_assigned_path', type=str,
                            default=r'/home/cimda/INNERDisk1/ZELIN_MEMB_DATA/CTransformer_cellular_map')
    arg_parser.add_argument('--raw_3d_data_root', type=str,
                            default=r'/home/cimda/INNERDisk1/ZELIN_MEMB_DATA/CMap CSahepr 34 packed membrane nucleus')
    arg_parser.add_argument('--name_dictionary_path', type=str,
                            default=r'/home/cimda/INNERDisk1/ZELIN_MEMB_DATA/CMap CSahepr 34 packed membrane nucleus/name_dictionary_TUNETr.csv')
    arg_parser.add_argument('--save_cell_wise_gui_folder', type=str,
                            default=r'/home/cimda/INNERDisk1/ZELIN_MEMB_DATA/testing_gui_folder')
    arg_parser.add_argument('--cell_fate_dictionary', type=str,
                            default=r'/home/cimda/INNERDisk1/ZELIN_MEMB_DATA/CMap CSahepr 34 packed membrane nucleus/CellFate.xls')
    arg_parser.add_argument('--to_save_fate_wise_gui_folder', type=str,
                            default=r'/home/cimda/INNERDisk1/ZELIN_MEMB_DATA/testing_fate_wise_gui_data')
    parsed_args = arg_parser.parse_args()

    is_generate_cell_wise_gui_data = parsed_args.is_generate_cell_wise_gui_data
    is_generate_fate_wise_gui_data = parsed_args.is_generate_fate_wise_gui_data

    # =====================calculate volume surface contact=====================================
    embryo_names = [name.strip() for name in parsed_args.embryo_names.split(',') if name.strip()]

    cell_identity_assigned_path = parsed_args.cell_identity_assigned_path
    raw_3d_data_root = parsed_args.raw_3d_data_root
    name_dictionary_path = parsed_args.name_dictionary_path
    save_cell_wise_gui_folder = parsed_args.save_cell_wise_gui_folder
    move_file(name_dictionary_path, save_cell_wise_gui_folder + "/name_dictionary.csv")
    cell_fate_dictionary = parsed_args.cell_fate_dictionary

    # stat_path = os.path.join(cell_identity_assigned_path, 'Statistics')

    label_name_dict = pd.read_csv(name_dictionary_path, index_col=0).to_dict()['0']
    name_label_dict = {value: key for key, value in label_name_dict.items()}

    if is_generate_cell_wise_gui_data:
        for idx, embryo_name in enumerate(embryo_names):
            raw_image_folder = os.path.join(raw_3d_data_root, embryo_name, 'RawMemb')
            segmented_cell_folder = os.path.join(cell_identity_assigned_path, embryo_name)
            stat_data_folder = os.path.join(cell_identity_assigned_path, 'Statistics')
            cd_file_path = os.path.join(raw_3d_data_root, embryo_name, 'CD{}.csv'.format(embryo_name))
            generate_cell_wise_gui_data(raw_image_folder, segmented_cell_folder, stat_data_folder,
                                        save_cell_wise_gui_folder, embryo_name, name_dictionary_path, cd_file_path)

    to_save_fate_wise_gui_folder = parsed_args.to_save_fate_wise_gui_folder
    # cell_wise_gui_data_folder = r'./middle_output/GUIDataCellWise'

    if is_generate_fate_wise_gui_data:
        fate_dictionary = {1: 'Death',
                           2: 'GermCell',
                           3: 'Intestin',
                           4: 'Muscle',
                           5: 'Neuron',
                           6: 'Other',
                           7: 'Pharynx',
                           8: 'Skin',
                           9: 'Unspecified'
                           }
        pd_name_dictionary = pd.DataFrame.from_dict(fate_dictionary, orient="index")
        pd_name_dictionary.to_csv(os.path.join(to_save_fate_wise_gui_folder,'name_dictionary.csv'))
        for idx, embryo_name in enumerate(embryo_names):
            generate_fate_wise_from_cell_wise_gui_data(cell_fate_dictionary, name_dictionary_path, save_cell_wise_gui_folder, embryo_name, to_save_fate_wise_gui_folder)
