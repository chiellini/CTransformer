# import denpendency library
import os
import glob
import torch
import random
import numpy as np

M = 2**32 -1

def get_membrane_file_list(root, membrane_list, suffix):
    memb_file_list = []
    # nuc_file_list = []
    for idx, embryo_name in enumerate(membrane_list):
        # print(embryo_name)
        # max_time = max_times[idx]
        memb_stacks = glob.glob(os.path.join(root, embryo_name, 'RawMemb', suffix))
        # nuc_stacks = glob.glob(os.path.join(root, embryo_name, 'RawNuc', suffix))
        memb_file_list = memb_file_list + memb_stacks
        # nuc_file_list=nuc_file_list+nuc_stacks
    return memb_file_list
#
# def pkload(fname):
#     with open(fname, "rb") as f:
#         return pickle.load(f)

#  initilization function for workers
def init_fn(worker):
    seed = torch.LongTensor(1).random_().item()
    seed = (seed + worker) % M
    np.random.seed(seed)
    random.seed(seed)
