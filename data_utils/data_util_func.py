# import denpendency library
import os
import glob
import torch
import random
import numpy as np

M = 2**32 -1

def get_all_stack(root, membrane_list, suffix, max_times):
    if suffix =='*.pkl':
        mid_dir="PklFile"
    elif suffix == '*.nii.gz':
        mid_dir= 'RawMemb'
    file_list = []
    for idx, embryo_name in enumerate(membrane_list):
        # print(embryo_name)
        max_time = max_times[idx]
        stacks = glob.glob(os.path.join(root, embryo_name, mid_dir, suffix))
        stacks = sorted(stacks)[:max_time] # don't worry, wouldn't leak
        file_list = file_list + stacks
    return file_list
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
