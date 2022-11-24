#  import dependency library
import os
import numpy as np
import torch
from torch.utils.data import Dataset
import pickle

# import user defined
from .data_util_func import get_all_stack
from .transforms import Compose, RandCrop, RandomFlip, NumpyType, RandomRotation, Pad, Resize, ContourEDT, RandomIntensityChange
from .augmentations import contour_distance, contour_distance_outside_negative

#=======================================
#  Import membrane datasets
#=======================================
#   data format: dict([raw_memb, raw_nuc, seg_nuc, 'seg_memb, seg_cell'])
class MembPklTrainData(Dataset):
    def __init__(self,membrane_names,root="DataSource",  for_train=True, mem_edt_threshold=15,return_target=True,
                 transforms=None, suffix="*.pkl", max_times=None,is_nuc=False):
        """

        :param membrane_names:
        :param root:
        :param for_train:
        :param return_target:
        :param transforms:
        :param suffix:
        :param max_times:
        """
        # if membrane_names is None:
        #     membrane_names = [name for name in os.listdir(root) if os.path.isdir(os.path.join(root, name))]
        # no seg nuc now
        self.paths = get_all_stack(root, membrane_names, suffix=suffix, max_times=max_times)
        self.file_names = [os.path.basename(path).split(".")[0] for path in self.paths]
        self.for_train = for_train
        self.is_nuc=is_nuc
        self.mem_edt_threshold=mem_edt_threshold
        self.return_target = return_target
        self.transforms = eval(transforms or "Identity()")  #
        self.size = self.get_size()

    def __getitem__(self, item):
        stack_name = self.file_names[item]
        with open(self.paths[item],'rb') as fp:
            loaded_dict = pickle.load(fp)  # Choose whether to need nucleus stack

        # todo: seg nucleus?
        if self.return_target and self.is_nuc:
            edt_nuc = contour_distance(loaded_dict["seg_nuc"], d_threshold=10)
            # todo: use different edt_threshold for raw mem, seg mem, and seg nuc?
            # target_distance = contour_distance(loaded_dict["seg_memb"], d_threshold=self.mem_edt_threshold)
            raw, seg_nuc, seg_dis = self.transforms([loaded_dict["raw_memb"], edt_nuc, loaded_dict["seg_memb"]],stack_name)
            raw, seg_nuc, seg_dis = self.volume2tensor([raw, seg_nuc, seg_dis], dim_order = [2, 0, 1])
            return raw, seg_nuc, seg_dis
        elif not self.return_target and self.is_nuc:
            edt_nuc = contour_distance(loaded_dict["seg_nuc"], d_threshold=10)
            raw, seg_nuc = self.transforms([loaded_dict["raw_memb"], edt_nuc],stack_name)
            raw, seg_nuc = self.volume2tensor([raw, seg_nuc], dim_order = [2, 0, 1])
            return raw, seg_nuc
        elif self.return_target and not self.is_nuc:
            # edt_nuc = contour_distance(loaded_dict["seg_nuc"], d_threshold=10)
            print('--getting edt of raw mem and labeled grouptruth--', item,stack_name)
            # target_distance = contour_distance(loaded_dict["seg_memb"], d_threshold=self.mem_edt_threshold)
            raw_mem, seg_mem = self.transforms([loaded_dict["raw_memb"],loaded_dict["seg_memb"]],stack_name)
            # print(self.transforms)
            # print(raw_mem,seg_mem)
            raw_mem,seg_mem = self.volume2tensor([raw_mem, seg_mem], dim_order=[2, 0, 1])
            return raw_mem,seg_mem

        #==================================== add time information =======================
        # tp = tp * torch.ones_like(raw) / 200.0
        # raw = torch.cat([raw, edt_nuc], dim=1)
        #==================================== add time information =======================
        #==================================== add nucleus distance channel================
        # if self.return_target:
        #     return raw, seg_nuc, seg_dis
        # else:
        #     return raw, seg_nuc

    def volume2tensor(self, volumes0, dim_order = None):
        volumes = volumes0 if isinstance(volumes0, list) else [volumes0]
        outputs = []
        for volume in volumes:
            volume = volume.transpose(dim_order)[np.newaxis, ...] # add one axis, 1D=>2D
            volume = np.ascontiguousarray(volume) #
            volume = torch.from_numpy(volume)
            outputs.append(volume)

        return outputs if isinstance(volumes0, list) else outputs[0]

    def get_size(self):
        with open(self.paths[0],'rb') as fp:
            raw_memb=pickle.load(fp)["raw_memb"]
        # raw_memb = pkload(self.paths[0])["raw_memb"]

        return raw_memb.shape

    def __len__(self):
        return len(self.file_names)

    def __str__(self):
        print(self.file_names)
        print('training embryo num: ',len(self.file_names))
        print('labelled dataset shape: ',self.size)
        print('is load nuc: ',self.is_nuc)
        print('is return membrane target(labelled membrane): ', self.return_target)
        return 'Training data'

    # def collate(self, batch):
    #     if len(batch) == 1:
    #         out_batch = [v for v in batch]
    #         out_batch = [x.unsqueeze(0) for x in out_batch]
    #     else:
    #         out_batch = [torch.stack(tuple(v)) for v in zip(*batch)]
    #
    #     return out_batch
