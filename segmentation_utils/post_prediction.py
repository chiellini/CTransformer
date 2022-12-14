# importing others' packages
import os
import glob
from tqdm import tqdm
import multiprocessing as mp

# importing users' package
from .ProcessLib import segment_membrane, get_eggshell, combine_division

def membrane2cell(args):
    '''

    :param args: transform binary membrane to separate regions using multiple processes
    :return:
    '''
    for embryo_name in args.test_embryos:
        embryo_mask = get_eggshell(embryo_name)

        file_names = glob.glob(os.path.join("./output",embryo_name, "SegMemb",'*.nii.gz'))
        parameters = []
        for file_name in file_names:
            parameters.append([embryo_name, file_name, embryo_mask])
            # segment_membrane([embryo_name, file_name, embryo_mask])
        mpPool = mp.Pool(mp.cpu_count() - 1)
        for _ in tqdm(mpPool.imap_unordered(segment_membrane, parameters), total=len(parameters), desc="{} membrane --> cell".format(embryo_name)):
            pass

def combine_cells(args):
    combine_division(args.test_embryos, args.max_times, overwrite=False)