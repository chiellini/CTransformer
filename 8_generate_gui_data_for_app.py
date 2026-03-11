import os.path
import argparse
import pandas as pd

from lineage_gui_utils.generate_gui import generate_cell_wise_gui_data, generate_fate_wise_from_cell_wise_gui_data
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
    arg_parser = argparse.ArgumentParser(description="Generate app-format GUI data (cell-wise/fate-wise).")
    arg_parser.add_argument('--is_generate_cell_wise_gui_data', type=str2bool, default=True)
    arg_parser.add_argument('--is_generate_fate_wise_gui_data', type=str2bool, default=True)
    arg_parser.add_argument('--embryo_names', type=str, default='181210plc1p1',
                            help='Comma-separated embryo names.')
    arg_parser.add_argument('--method_name', type=str, default='TUNETr')
    arg_parser.add_argument('--app_running_data_path', type=str, default=r'/home/cimda/zelinli/CellAppData')
    arg_parser.add_argument('--cell_fate_dictionary', type=str, default=r'/home/cimda/zelinli/CellAppData/CellFate.xls')
    arg_parser.add_argument('--name_dictionary_path', type=str, default=r'/home/cimda/zelinli/CellAppData/name_dictionary.csv')
    arg_parser.add_argument('--save_cell_wise_gui_folder', type=str, default=r'/home/cimda/zelinli/CellAppData/testing_cell_wise_gui')
    arg_parser.add_argument('--to_save_fate_wise_gui_folder', type=str, default=r'/home/cimda/zelinli/CellAppData/testing_fate_wise_gui')
    parsed_args = arg_parser.parse_args()

    is_generate_cell_wise_gui_data = parsed_args.is_generate_cell_wise_gui_data
    is_generate_fate_wise_gui_data = parsed_args.is_generate_fate_wise_gui_data
    embryo_names = [name.strip() for name in parsed_args.embryo_names.split(',') if name.strip()]
    method_name = parsed_args.method_name

    app_running_data_path = parsed_args.app_running_data_path
    stat_data_folder = os.path.join(app_running_data_path, 'Statistics')
    cell_fate_dictionary = parsed_args.cell_fate_dictionary
    name_dictionary_path = parsed_args.name_dictionary_path

    save_cell_wise_gui_folder = parsed_args.save_cell_wise_gui_folder
    move_file(name_dictionary_path, save_cell_wise_gui_folder + "/name_dictionary.csv")

    label_name_dict = pd.read_csv(name_dictionary_path, index_col=0).to_dict()['0']
    name_label_dict = {value: key for key, value in label_name_dict.items()}

    if is_generate_cell_wise_gui_data:
        for embryo_name in embryo_names:
            raw_image_folder = os.path.join(app_running_data_path, 'RawStack', embryo_name, 'RawMemb')
            segmented_unified_folder = os.path.join(
                app_running_data_path, 'SegStack', embryo_name, method_name, 'SegCellUnified'
            )
            cd_file_path = os.path.join(app_running_data_path, 'CDfiles', '{}.csv'.format(embryo_name))
            generate_cell_wise_gui_data(
                raw_image_folder, segmented_unified_folder, stat_data_folder,
                save_cell_wise_gui_folder, embryo_name, name_dictionary_path, cd_file_path
            )

    to_save_fate_wise_gui_folder = parsed_args.to_save_fate_wise_gui_folder

    if is_generate_fate_wise_gui_data:
        fate_dictionary = {
            1: 'Death',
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
        pd_name_dictionary.to_csv(os.path.join(to_save_fate_wise_gui_folder, 'name_dictionary.csv'))
        for embryo_name in embryo_names:
            generate_fate_wise_from_cell_wise_gui_data(
                cell_fate_dictionary, name_dictionary_path, save_cell_wise_gui_folder,
                embryo_name, to_save_fate_wise_gui_folder
            )
