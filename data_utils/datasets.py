#  import dependency library
import glob
import os
import numpy as np
import torch
from torch.utils.data import Dataset
import pickle
import nibabel as nib

# import user defined
from .data_util_func import get_all_stack
from .transforms import Compose, RandCrop, RandomFlip, NumpyType, RandomRotation, Pad, Resize, ContourEDT, \
    RandomIntensityChange
from .augmentations import contour_distance, contour_distance_for_nuc_and_mem

# =======================================
#  Import membrane datasets for testing
# =======================================
class MembPklTestDataset(Dataset):
    """
    not to include different groundtruth here
    """

    def __init__(self, membrane_names, root="DataSource/nuc_labelled", for_train=True, nuc_edt_threshold=15, mem_edt_threshold=15,
                 is_input_nuc_channel=False,
                 transforms=None, suffix="*.nii.gz", max_times=None,
                 is_input_pixel_to_nuc_dis=False,
                 is_labelled_nuc=False

                 ):
        """

        :param membrane_names:
        :param root:
        :param for_train:
        :param is_labelled_memb:
        :param transforms:
        :param suffix:
        :param max_times:
        """
        self.paths = get_all_stack(root, membrane_names, suffix=suffix, max_times=max_times)
        print(self.paths)
        self.file_names = [os.path.basename(path).split(".")[0] for path in self.paths]
        self.is_input_nuc_channel = is_input_nuc_channel
        self.is_input_pixel_to_nuc_dis = is_input_pixel_to_nuc_dis
        self.mem_edt_threshold = mem_edt_threshold
        # self.is_labelled_memb = is_labelled_memb
        self.transforms = eval(transforms or "Identity()")  #
        self.suffix = suffix

        self.size = self.get_raw_size()

    def __getitem__(self, item):
        stack_name = self.file_names[item]
        loaded_dict = None
        # print(self.suffix,'self.suffix is *.nii.gz ',self.suffix is '*.nii.gz')
        if self.suffix == '.pkl':
            with open(self.paths[item], 'rb') as fp:
                loaded_dict = pickle.load(fp)  # Choose whether to need nucleus stack
        elif self.suffix == '*.nii.gz':
            raw_memb_nii_arr = nib.load(self.paths[item]).get_fdata()

        if self.is_input_pixel_to_nuc_dis and self.is_input_nuc_channel:
            # -----------------groudtruth-------------------------
            # edt_nuc = contour_distance(loaded_dict["seg_nuc"], d_threshold=self.nuc_edt_threshold)
            if self.mem_edt_threshold:
                labelled_memb = contour_distance(loaded_dict["seg_memb"], d_threshold=self.mem_edt_threshold)
            else:
                labelled_memb = loaded_dict["seg_memb"]
            # -----------------data input------------------------
            raw_memb, raw_nuc, raw_pixel_to_nuc_dis, seg_edt_memb = self.transforms(
                [loaded_dict["raw_memb"], loaded_dict["raw_nuc"], loaded_dict['nuc_distance'], labelled_memb],
                stack_name)
            raw_image_2channel = np.stack([raw_memb, raw_nuc, raw_pixel_to_nuc_dis],
                                          axis=0)  # [Channel, Height(x), Width(y),Depth(z)] : 3, 205, 285, 134
            x_raw_image = self.volume2tensor(raw_image_2channel, add_channel=False,
                                             dim_order=[0, 3, 1, 2])  # [ Channel, Depth, Height, Width]
            seg_edt_memb_nuc = self.volume2tensor(seg_edt_memb, add_channel=True, dim_order=[2, 0, 1])
            return x_raw_image, seg_edt_memb_nuc
        elif self.is_input_nuc_channel:
            # todo: use different edt_threshold for raw mem, seg mem, and seg nuc?
            labelled_memb = contour_distance(loaded_dict["seg_memb"], d_threshold=self.mem_edt_threshold)
            raw_memb, raw_nuc, seg_edt_memb = self.transforms(
                [loaded_dict["raw_memb"], loaded_dict["raw_nuc"], labelled_memb], stack_name)
            raw_image_2channel = np.stack([raw_memb, raw_nuc],
                                          axis=0)  # [Channel, Height(x), Width(y),Depth(z)] : 2, 205, 285, 134
            x_raw_image = self.volume2tensor(raw_image_2channel, add_channel=False,
                                             dim_order=[0, 3, 1, 2])  # [Channel, Depth, Height, Width]
            seg_edt_memb_nuc = self.volume2tensor(seg_edt_memb, add_channel=True, dim_order=[2, 0, 1])
            return x_raw_image, seg_edt_memb_nuc
        elif not self.is_input_nuc_channel:
            if loaded_dict:
                raw_memb = self.transforms([loaded_dict["raw_memb"]], stack_name)
                # print(self.transforms)
                # print(raw_mem,seg_mem)
                raw_memb = self.volume2tensor([raw_memb], dim_order=[2, 0, 1])
                return raw_memb
            else:
                raw_memb = self.transforms([raw_memb_nii_arr], stack_name)
                # print(self.transforms)
                # print('transformed',raw_memb[0].shape)
                raw_memb = self.volume2tensor(raw_memb, add_channel=True, dim_order=[2, 0, 1])
                # print('volume2tensor to network', raw_memb[0].shape)
                return raw_memb

    def volume2tensor(self, volumes0, add_channel=True, dim_order=None):

        '''

        :param volumes0: raw_memb, seg_memb, raw_nuc, seg_nuc
        :param dim_order:
        :return:
        '''
        volumes = volumes0 if isinstance(volumes0, list) else [volumes0]
        outputs = []
        for volume in volumes:
            # add one axis, 3D=>4D add channel
            if add_channel:
                volume = volume.transpose(dim_order)[np.newaxis, ...]  # add a batch size dimension here
            else:
                volume = volume.transpose(dim_order)
            # print(volume.shape)
            volume = np.ascontiguousarray(volume)  #
            # print(volume.shape)
            volume = torch.from_numpy(volume)
            outputs.append(volume)

        return outputs if isinstance(volumes0, list) else outputs[0]

    def __len__(self):
        return len(self.file_names)

    def __str__(self):
        print(self.file_names)
        print('training embryo num: ', len(self.file_names))
        print('labelled dataset shape: ', self.size)
        print('is load nuc: ', self.is_input_nuc_channel)
        return 'Validating data'

    def get_raw_size(self):
        if self.suffix == '*.pkl':
            with open(self.paths[0], 'rb') as fp:
                raw_memb = pickle.load(fp)["raw_memb"]
            # raw_memb = pkload(self.paths[0])["raw_memb"]
            return raw_memb.shape
        elif self.suffix == '*.nii.gz':
            return nib.load(self.paths[0]).get_fdata().shape

    def get_embryo_names(self):
        return self.file_names

# =======================================
#  Import membrane datasets for
#  evaluation and validation
# =======================================
class MembPklValidateDataset(Dataset):
    """
    not to include different groundtruth here
    """

    def __init__(self, root="DataSource", nuc_edt_threshold=15, mem_edt_threshold=15,
                 is_input_nuc_channel=False,
                 transforms=None, suffix="*.nii.gz",
                 is_input_pixel_to_nuc_dis=False,
                 is_labelled_nuc=False):
        """

        :param membrane_names:
        :param root:
        :param for_train:
        :param is_labelled_memb:
        :param transforms:
        :param suffix:
        :param max_times:
        """
        self.suffix = suffix
        self.paths = glob.glob(os.path.join(root, suffix))
        self.file_names = [os.path.basename(path).split(".")[0] for path in self.paths]
        self.is_input_nuc_channel = is_input_nuc_channel
        self.is_input_pixel_to_nuc_dis = is_input_pixel_to_nuc_dis
        self.mem_edt_threshold = mem_edt_threshold
        # self.is_labelled_memb = is_labelled_memb
        self.transforms = eval(transforms or "Identity()")  #
        self.size = self.get_raw_size()

    def __getitem__(self, item):
        stack_name = self.file_names[item]
        loaded_dict = False
        # print(self.suffix,'self.suffix is *.nii.gz ',self.suffix is '*.nii.gz')
        if self.suffix == '.pkl':
            with open(self.paths[item], 'rb') as fp:
                loaded_dict = pickle.load(fp)  # Choose whether to need nucleus stack
        elif self.suffix == '*.nii.gz':
            raw_memb_nii_arr = nib.load(self.paths[item]).get_fdata()

        if self.is_input_pixel_to_nuc_dis and self.is_input_nuc_channel:
            # -----------------groudtruth-------------------------
            # edt_nuc = contour_distance(loaded_dict["seg_nuc"], d_threshold=self.nuc_edt_threshold)
            if self.mem_edt_threshold:
                labelled_memb = contour_distance(loaded_dict["seg_memb"], d_threshold=self.mem_edt_threshold)
            else:
                labelled_memb = loaded_dict["seg_memb"]
            # -----------------data input------------------------
            raw_memb, raw_nuc, raw_pixel_to_nuc_dis, seg_edt_memb = self.transforms(
                [loaded_dict["raw_memb"], loaded_dict["raw_nuc"], loaded_dict['nuc_distance'], labelled_memb],
                stack_name)
            raw_image_2channel = np.stack([raw_memb, raw_nuc, raw_pixel_to_nuc_dis],
                                          axis=0)  # [Channel, Height(x), Width(y),Depth(z)] : 3, 205, 285, 134
            x_raw_image = self.volume2tensor(raw_image_2channel, add_channel=False,
                                             dim_order=[0, 3, 1, 2])  # [ Channel, Depth, Height, Width]
            seg_edt_memb_nuc = self.volume2tensor(seg_edt_memb, add_channel=True, dim_order=[2, 0, 1])
            return x_raw_image, seg_edt_memb_nuc
        elif self.is_input_nuc_channel:
            # todo: use different edt_threshold for raw mem, seg mem, and seg nuc?
            labelled_memb = contour_distance(loaded_dict["seg_memb"], d_threshold=self.mem_edt_threshold)
            raw_memb, raw_nuc, seg_edt_memb = self.transforms(
                [loaded_dict["raw_memb"], loaded_dict["raw_nuc"], labelled_memb], stack_name)
            raw_image_2channel = np.stack([raw_memb, raw_nuc],
                                          axis=0)  # [Channel, Height(x), Width(y),Depth(z)] : 2, 205, 285, 134
            x_raw_image = self.volume2tensor(raw_image_2channel, add_channel=False,
                                             dim_order=[0, 3, 1, 2])  # [Channel, Depth, Height, Width]
            seg_edt_memb_nuc = self.volume2tensor(seg_edt_memb, add_channel=True, dim_order=[2, 0, 1])
            return x_raw_image, seg_edt_memb_nuc
        elif not self.is_input_nuc_channel:
            if loaded_dict:
                raw_memb = self.transforms([loaded_dict["raw_memb"]], stack_name)
                # print(self.transforms)
                # print(raw_mem,seg_mem)
                raw_memb = self.volume2tensor([raw_memb], dim_order=[2, 0, 1])
                return raw_memb
            else:
                raw_memb = self.transforms([raw_memb_nii_arr], stack_name)
                # print(self.transforms)
                # print('transformed',raw_memb[0].shape)
                raw_memb = self.volume2tensor(raw_memb, add_channel=True, dim_order=[2, 0, 1])
                # print('volume2tensor to network', raw_memb[0].shape)
                return raw_memb

        # ==================================== add time information =======================
        # tp = tp * torch.ones_like(raw) / 200.0
        # raw = torch.cat([raw, edt_nuc], dim=1)
        # ==================================== add time information =======================
        # ==================================== add nucleus distance channel================
        # if self.return_target:
        #     return raw, seg_nuc, seg_dis
        # else:
        #     return raw, seg_nuc

    def volume2tensor(self, volumes0, add_channel=True, dim_order=None):

        '''

        :param volumes0: raw_memb, seg_memb, raw_nuc, seg_nuc
        :param dim_order:
        :return:
        '''
        volumes = volumes0 if isinstance(volumes0, list) else [volumes0]
        outputs = []
        for volume in volumes:
            # add one axis, 3D=>4D add channel
            if add_channel:
                volume = volume.transpose(dim_order)[np.newaxis, ...]  # add a batch size dimension here
            else:
                volume = volume.transpose(dim_order)
            # print(volume.shape)
            volume = np.ascontiguousarray(volume)  #
            # print(volume.shape)
            volume = torch.from_numpy(volume)
            outputs.append(volume)

        return outputs if isinstance(volumes0, list) else outputs[0]

    def __len__(self):
        return len(self.file_names)

    def __str__(self):
        print(self.file_names)
        print('training embryo num: ', len(self.file_names))
        print('labelled dataset shape: ', self.size)
        print('is load nuc: ', self.is_input_nuc_channel)
        return 'Validating data'

    def get_raw_size(self):
        if self.suffix == '*.pkl':
            with open(self.paths[0], 'rb') as fp:
                raw_memb = pickle.load(fp)["raw_memb"]
            # raw_memb = pkload(self.paths[0])["raw_memb"]
            return raw_memb.shape
        elif self.suffix == '*.nii.gz':
            return nib.load(self.paths[0]).get_fdata().shape

    def get_embryo_names(self):
        return self.file_names


# =======================================
#  Import membrane datasets for training
# =======================================
#   data format: dict([raw_memb, raw_nuc, seg_nuc, 'seg_memb, seg_cell'])
class MembPklTrainDataset(Dataset):
    """
    not to include different groundtruth here
    """

    def __init__(self, membrane_names, root="DataSource", for_train=True, nuc_edt_threshold=15, mem_edt_threshold=15,
                 is_input_nuc_channel=False,
                 transforms=None, suffix="*.pkl", max_times=None,
                 is_input_pixel_to_nuc_dis=False,
                 is_labelled_nuc=False):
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
        self.is_input_nuc_channel = is_input_nuc_channel
        self.is_input_pixel_to_nuc_dis = is_input_pixel_to_nuc_dis
        self.mem_edt_threshold = mem_edt_threshold
        # self.is_labelled_memb = is_labelled_memb
        self.transforms = eval(transforms or "Identity()")  #
        self.suffix = suffix

        self.size = self.get_raw_size()

    def __getitem__(self, item):
        stack_name = self.file_names[item]
        # print('loading ', self.paths[item])
        with open(self.paths[item], 'rb') as fp:
            loaded_dict = pickle.load(fp)  # Choose whether to need nucleus stack

        # seg memb must exist, otherwise what to train????
        if self.for_train:
            if self.is_input_pixel_to_nuc_dis and self.is_input_nuc_channel:
                # -----------------groudtruth-------------------------
                # edt_nuc = contour_distance(loaded_dict["seg_nuc"], d_threshold=self.nuc_edt_threshold)
                if self.mem_edt_threshold:
                    labelled_memb = contour_distance(loaded_dict["seg_memb"], d_threshold=self.mem_edt_threshold)
                else:
                    labelled_memb = loaded_dict["seg_memb"]
                # -----------------data input------------------------
                raw_memb, raw_nuc, raw_pixel_to_nuc_dis, seg_edt_memb = self.transforms(
                    [loaded_dict["raw_memb"], loaded_dict["raw_nuc"], loaded_dict['nuc_distance'], labelled_memb],
                    stack_name)
                raw_image_2channel = np.stack([raw_memb, raw_nuc, raw_pixel_to_nuc_dis],
                                              axis=0)  # [Channel, Height(x), Width(y),Depth(z)] : 3, 205, 285, 134
                x_raw_image = self.volume2tensor(raw_image_2channel, add_channel=False,
                                                 dim_order=[0, 3, 1, 2])  # [ Channel, Depth, Height, Width]
                seg_edt_memb_nuc = self.volume2tensor(seg_edt_memb, add_channel=True, dim_order=[2, 0, 1])
                return x_raw_image, seg_edt_memb_nuc
            elif self.is_input_nuc_channel:
                # todo: use different edt_threshold for raw mem, seg mem, and seg nuc?
                labelled_memb = contour_distance(loaded_dict["seg_memb"], d_threshold=self.mem_edt_threshold)
                raw_memb, raw_nuc, seg_edt_memb = self.transforms(
                    [loaded_dict["raw_memb"], loaded_dict["raw_nuc"], labelled_memb], stack_name)
                raw_image_2channel = np.stack([raw_memb, raw_nuc],
                                              axis=0)  # [Channel, Height(x), Width(y),Depth(z)] : 2, 205, 285, 134
                x_raw_image = self.volume2tensor(raw_image_2channel, add_channel=False,
                                                 dim_order=[0, 3, 1, 2])  # [Channel, Depth, Height, Width]
                seg_edt_memb_nuc = self.volume2tensor(seg_edt_memb, add_channel=True, dim_order=[2, 0, 1])
                # print('raw_image_2channel  ', type(raw_image_2channel),raw_image_2channel.shape)
                # print('input raw image 2 channel [Channel, Depth, Height, Width] ', type(x_raw_image),x_raw_image.shape)
                # print('labelled image edt [Channel, Depth, Height, Width]',type(seg_edt_memb_nuc),seg_edt_memb_nuc.shape)
                return x_raw_image, seg_edt_memb_nuc

            elif not self.is_input_nuc_channel:
                if self.mem_edt_threshold:
                    # print('--getting edt of raw mem and labeled grouptruth--', item, stack_name)
                    labelled_memb = contour_distance(loaded_dict["seg_memb"], d_threshold=self.mem_edt_threshold)
                else:
                    labelled_memb = loaded_dict["seg_memb"]
                raw_memb, seg_memb = self.transforms([loaded_dict["raw_memb"], labelled_memb], stack_name)
                # print(self.transforms)
                # print(raw_mem,seg_mem)
                raw_memb, seg_memb = self.volume2tensor([raw_memb, seg_memb], dim_order=[2, 0, 1])
                return raw_memb, seg_memb
        else:
            if self.is_input_pixel_to_nuc_dis and self.is_input_nuc_channel:
                # -----------------data input------------------------
                raw_memb, raw_nuc, raw_pixel_to_nuc_dis = self.transforms(
                    [loaded_dict["raw_memb"], loaded_dict["raw_nuc"], loaded_dict['nuc_distance']],
                    stack_name)
                raw_image_2channel = np.stack([raw_memb, raw_nuc, raw_pixel_to_nuc_dis],
                                              axis=0)  # [Channel, Height(x), Width(y),Depth(z)] : 3, 205, 285, 134
                x_raw_image = self.volume2tensor(raw_image_2channel, add_channel=False,
                                                 dim_order=[0, 3, 1, 2])  # [ Channel, Depth, Height, Width]
                return x_raw_image
            elif self.is_input_nuc_channel:
                # todo: use different edt_threshold for raw mem, seg mem, and seg nuc?
                raw_memb, raw_nuc = self.transforms([loaded_dict["raw_memb"], loaded_dict["raw_nuc"]], stack_name)
                raw_image_2channel = np.stack([raw_memb, raw_nuc],
                                              axis=0)  # [Channel, Height(x), Width(y),Depth(z)] : 2, 205, 285, 134
                x_raw_image = self.volume2tensor(raw_image_2channel, add_channel=False,
                                                 dim_order=[0, 3, 1, 2])  # [Channel, Depth, Height, Width]
                return x_raw_image

            elif not self.is_input_nuc_channel:
                raw_memb = self.transforms([loaded_dict["raw_memb"]], stack_name)
                print(self.transforms)
                print(type(raw_memb, len(raw_memb)))
                raw_memb = self.volume2tensor(raw_memb, dim_order=[2, 0, 1])
                print(type)

                return raw_memb

        # ==================================== add time information =======================
        # tp = tp * torch.ones_like(raw) / 200.0
        # raw = torch.cat([raw, edt_nuc], dim=1)
        # ==================================== add time information =======================
        # ==================================== add nucleus distance channel================
        # if self.return_target:
        #     return raw, seg_nuc, seg_dis
        # else:
        #     return raw, seg_nuc

    def volume2tensor(self, volumes0, add_channel=True, dim_order=None):

        '''

        :param volumes0: raw_memb, seg_memb, raw_nuc, seg_nuc
        :param dim_order:
        :return:
        '''
        volumes = volumes0 if isinstance(volumes0, list) else [volumes0]
        outputs = []
        for volume in volumes:
            # add one axis, 3D=>4D add channel
            if add_channel:
                volume = volume.transpose(dim_order)[np.newaxis, ...]  # add a batch size dimension here
            else:
                volume = volume.transpose(dim_order)
            # print(volume.shape)
            volume = np.ascontiguousarray(volume)  #
            # print(volume.shape)
            volume = torch.from_numpy(volume)
            outputs.append(volume)

        return outputs if isinstance(volumes0, list) else outputs[0]

    def get_raw_size(self):
        if self.suffix == '*.pkl':
            # print(self.paths[0])
            with open(self.paths[0], 'rb') as fp:
                raw_memb = pickle.load(fp)["raw_memb"]
            # raw_memb = pkload(self.paths[0])["raw_memb"]
            return raw_memb.shape
        elif self.suffix == '*.nii.gz':
            return nib.load(self.paths[0]).get_fdata().shape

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
    def get_embryo_names(self):
        return self.file_names


# =======================================
#  Import membrane datasets
# =======================================
#   data format: dict([raw_memb, raw_nuc, seg_nuc, 'seg_memb, seg_cell'])
class MemNucEdtTrainDataset(MembPklTrainDataset):
    """
    include different groundtruth here
    """

    def __init__(self, membrane_names, root="DataSource", for_train=True, mem_edt_threshold=15, nuc_edt_threshold=15,
                 is_input_pixel_to_nuc_dis=False,
                 transforms=None, suffix="*.pkl", max_times=None):
        super().__init__(membrane_names, root, for_train, mem_edt_threshold, transforms, suffix, max_times,
                         is_input_pixel_to_nuc_dis)
        self.nuc_edt_threshold = nuc_edt_threshold

    def __getitem__(self, item):
        stack_name = self.file_names[item]
        with open(self.paths[item], 'rb') as fp:
            loaded_dict = pickle.load(fp)  # Choose whether to need nucleus stack

        if self.is_input_pixel_to_nuc_dis:
            # -----------------groudtruth-------------------------
            edt_memb_nuc = contour_distance_for_nuc_and_mem(loaded_dict["seg_memb"], loaded_dict["seg_nuc"],
                                                            mem_edt_threshold=self.mem_edt_threshold,
                                                            nuc_edt_threshold=self.nuc_edt_threshold)
            # -----------------data input------------------------
            raw_memb, raw_nuc, raw_pixel_to_nuc_dis, seg_edt_memb_nuc = self.transforms(
                [loaded_dict["raw_memb"], loaded_dict["raw_nuc"], loaded_dict['nuc_distance'], edt_memb_nuc],
                stack_name)
            raw_image_3channel = np.stack([raw_memb, raw_nuc, raw_pixel_to_nuc_dis],
                                          axis=0)  # [Channel, Height(x), Width(y),Depth(z)] : 3, 205, 285, 134
            x_raw_image = self.volume2tensor(raw_image_3channel, add_channel=False,
                                             dim_order=[0, 3, 1, 2])  # [Batch Size, Channel, Depth, Height, Width]
            seg_edt_memb_nuc = self.volume2tensor(seg_edt_memb_nuc, add_channel=True, dim_order=[2, 0, 1])
            # print('raw_image_2channel  ', type(raw_image_2channel),raw_image_2channel.shape)
            # print('input raw image 2 channel [Channel, Depth, Height, Width] ', type(x_raw_image),x_raw_image.shape)
            # print('labelled image edt [Channel, Depth, Height, Width]',type(seg_edt_memb_nuc),seg_edt_memb_nuc.shape)
            return x_raw_image, seg_edt_memb_nuc
        elif not self.is_input_pixel_to_nuc_dis:
            edt_memb_nuc = contour_distance_for_nuc_and_mem(loaded_dict["seg_memb"], loaded_dict["seg_nuc"],
                                                            mem_edt_threshold=self.mem_edt_threshold,
                                                            nuc_edt_threshold=self.nuc_edt_threshold)
            raw_memb, raw_nuc, seg_edt_memb_nuc = self.transforms(
                [loaded_dict["raw_memb"], loaded_dict["raw_nuc"], edt_memb_nuc], stack_name)
            raw_image_2channel = np.stack([raw_memb, raw_nuc],
                                          axis=0)  # [Channel, Height(x), Width(y),Depth(z)] : 2, 205, 285, 134
            x_raw_image = self.volume2tensor(raw_image_2channel, add_channel=False,
                                             dim_order=[0, 3, 1, 2])  # [Batch Size, Channel, Depth, Height, Width]
            seg_edt_memb_nuc = self.volume2tensor(seg_edt_memb_nuc, add_channel=True, dim_order=[2, 0, 1])
            # print('raw_image_2channel  ', type(raw_image_2channel),raw_image_2channel.shape)
            # print('input raw image 2 channel [Channel, Depth, Height, Width] ', type(x_raw_image),x_raw_image.shape)
            # print('labelled image edt [Channel, Depth, Height, Width]',type(seg_edt_memb_nuc),seg_edt_memb_nuc.shape)
            return x_raw_image, seg_edt_memb_nuc
