#  import dependency library
import os
import numpy as np
import torch
from torch.utils.data import Dataset
import pickle


# import user defined
from .data_util_func import get_all_stack
from .transforms import Compose, RandCrop, RandomFlip, NumpyType, RandomRotation, Pad, Resize, ContourEDT, \
    RandomIntensityChange
from .augmentations import contour_distance, contour_distance_outside_negative


# =======================================
#  Import membrane datasets
# =======================================
#   data format: dict([raw_memb, raw_nuc, seg_nuc, 'seg_memb, seg_cell'])
class MembPklTrainData(Dataset):
    def __init__(self, membrane_names, root="DataSource", for_train=True, mem_edt_threshold=15, nuc_edt_threshold=15,
                 is_labelled_memb=True,
                 transforms=None, suffix="*.pkl", max_times=None, is_labelled_nuc=False,is_pixel_to_nuc_dis=False):
        """

        :param membrane_names:
        :param root:
        :param for_train:
        :param is_labelled_memb:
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
        self.is_labelled_nuc = is_labelled_nuc
        self.is_pixel_to_nuc_dis=is_pixel_to_nuc_dis
        self.nuc_edt_threshold = nuc_edt_threshold
        self.mem_edt_threshold = mem_edt_threshold
        self.is_labelled_memb = is_labelled_memb
        self.transforms = eval(transforms or "Identity()")  #
        self.size = self.get_size()

    def __getitem__(self, item):
        stack_name = self.file_names[item]
        with open(self.paths[item], 'rb') as fp:
            loaded_dict = pickle.load(fp)  # Choose whether to need nucleus stack

        # todo: seg nucleus?
        if self.is_pixel_to_nuc_dis and self.is_labelled_memb and self.is_labelled_nuc:
            # -----------------groudtruth-------------------------
            edt_nuc = contour_distance(loaded_dict["seg_nuc"], d_threshold=self.nuc_edt_threshold)
            edt_memb = contour_distance(loaded_dict["seg_memb"], d_threshold=self.mem_edt_threshold)
            # -----------------data input------------------------
            raw_memb, raw_nuc, seg_memb, seg_nuc = self.transforms(
                [loaded_dict["raw_memb"], loaded_dict["raw_nuc"], loaded_dict['nuc_distance'],edt_memb, edt_nuc],
                stack_name)
            raw_memb, raw_nuc, seg_memb, seg_nuc = self.volume2tensor([raw_memb, raw_nuc, seg_memb, seg_nuc],
                                                                      dim_order=[2, 0, 1])
            return raw_memb, raw_nuc, seg_memb, seg_nuc
        elif self.is_labelled_memb and self.is_labelled_nuc:
            # todo: use different edt_threshold for raw mem, seg mem, and seg nuc?
            edt_nuc = contour_distance(loaded_dict["seg_nuc"], d_threshold=self.nuc_edt_threshold)
            edt_memb = contour_distance(loaded_dict["seg_memb"], d_threshold=self.mem_edt_threshold)
            raw_memb, raw_nuc,seg_memb,seg_nuc = self.transforms([loaded_dict["raw_memb"], loaded_dict["raw_nuc"],edt_memb,edt_nuc],
                                                    stack_name)
            raw_memb, raw_nuc,seg_memb,seg_nuc = self.volume2tensor([raw_memb, raw_nuc,seg_memb,seg_nuc], dim_order=[2, 0, 1])
            return raw_memb, raw_nuc,seg_memb,seg_nuc
        elif not self.is_labelled_memb and self.is_labelled_nuc:
            edt_nuc = contour_distance(loaded_dict["seg_nuc"], d_threshold=self.nuc_edt_threshold)
            raw_memb, raw_nuc,seg_nuc = self.transforms([loaded_dict["raw_memb"],loaded_dict["raw_nuc"], edt_nuc], stack_name)
            raw_memb, raw_nuc,seg_nuc  = self.volume2tensor([raw_memb, raw_nuc,seg_nuc], dim_order=[2, 0, 1])
            return raw_memb, raw_nuc,seg_nuc
        elif self.is_labelled_memb and not self.is_labelled_nuc:
            print('--getting edt of raw mem and labeled grouptruth--', item, stack_name)
            seg_memb = contour_distance(loaded_dict["seg_memb"], d_threshold=self.mem_edt_threshold)
            raw_memb, seg_memb = self.transforms([loaded_dict["raw_memb"], seg_memb], stack_name)
            # print(self.transforms)
            # print(raw_mem,seg_mem)
            raw_memb, seg_memb= self.volume2tensor([raw_memb, seg_memb], dim_order=[2, 0, 1])
            return raw_memb, seg_memb

        # ==================================== add time information =======================
        # tp = tp * torch.ones_like(raw) / 200.0
        # raw = torch.cat([raw, edt_nuc], dim=1)
        # ==================================== add time information =======================
        # ==================================== add nucleus distance channel================
        # if self.return_target:
        #     return raw, seg_nuc, seg_dis
        # else:
        #     return raw, seg_nuc



    def volume2tensor(self, volumes0, dim_order=None):

        '''

        :param volumes0: raw_memb, seg_memb, raw_nuc, seg_nuc
        :param dim_order:
        :return:
        '''
        volumes = volumes0 if isinstance(volumes0, list) else [volumes0]
        outputs = []
        for volume in volumes:
            # add one axis, 1D=>2D
            volume = volume.transpose(dim_order)[np.newaxis, ...]
            volume = np.ascontiguousarray(volume)  #
            volume = torch.from_numpy(volume)
            outputs.append(volume)

        return outputs if isinstance(volumes0, list) else outputs[0]

    def get_size(self):
        with open(self.paths[0], 'rb') as fp:
            raw_memb = pickle.load(fp)["raw_memb"]
        # raw_memb = pkload(self.paths[0])["raw_memb"]

        return raw_memb.shape

    def __len__(self):
        return len(self.file_names)

    def __str__(self):
        print(self.file_names)
        print('training embryo num: ', len(self.file_names))
        print('labelled dataset shape: ', self.size)
        print('is load nuc: ', self.is_labelled_nuc)
        print('is return membrane target(labelled membrane): ', self.is_labelled_memb)
        return 'Training data'

    # def collate(self, batch):
    #     if len(batch) == 1:
    #         out_batch = [v for v in batch]
    #         out_batch = [x.unsqueeze(0) for x in out_batch]
    #     else:
    #         out_batch = [torch.stack(tuple(v)) for v in zip(*batch)]
    #
    #     return out_batch
