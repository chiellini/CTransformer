#  import dependency library
import glob
import os
import numpy as np
import torch
from torch.utils.data import Dataset
import pickle
import nibabel as nib

from utils.data_io import nib_load
# import user defined
from .data_util_func import get_membrane_file_list
from .transforms import Compose, RandCrop, RandomFlip, NumpyType, RandomRotation, Pad, Resize, ContourEDT, \
    RandomIntensityChange, CenterCrop
from .augmentations import contour_distance, contour_distance_for_nuc_and_mem


def _filter_run_paths_by_timepoint(paths, timepoints=None, timepoint_min=None, timepoint_max=None):
    selected_timepoints = None
    if timepoints is not None:
        selected_timepoints = {int(timepoint) for timepoint in timepoints}

    filtered_paths = []
    for path in paths:
        stack_name = os.path.basename(path).split(".")[0]
        parts = stack_name.split('_')
        if len(parts) < 2 or not parts[1].isdigit():
            continue
        timepoint = int(parts[1])
        if selected_timepoints is not None and timepoint not in selected_timepoints:
            continue
        if timepoint_min is not None and timepoint < int(timepoint_min):
            continue
        if timepoint_max is not None and timepoint > int(timepoint_max):
            continue
        filtered_paths.append(path)
    return filtered_paths


# =======================================
#  Import membrane datasets for testing
# =======================================
class NiigzRunDataset(Dataset):
    """
    not to include different groundtruth here
    """

    def __init__(self, embryo_names, root="./DataSource/RunningDataset",
                 is_input_nuc_channel=False,
                 transforms=None, suffix="*.nii.gz",
                 timepoints=None,
                 timepoint_min=None,
                 timepoint_max=None):
        """

        :param embryo_names:
        :param root:
        :param for_train:
        :param is_labelled_memb:
        :param transforms:
        :param suffix:
        :param max_times:
        """
        self.data_root=root
        self.paths_memb= get_membrane_file_list(root, embryo_names, suffix=suffix)
        if timepoints is not None or timepoint_min is not None or timepoint_max is not None:
            self.paths_memb = _filter_run_paths_by_timepoint(
                self.paths_memb,
                timepoints=timepoints,
                timepoint_min=timepoint_min,
                timepoint_max=timepoint_max,
            )
        # print(self.paths)
        self.embryo_tp_names = [os.path.basename(path).split(".")[0] for path in self.paths_memb]
        self.is_input_nuc_channel = is_input_nuc_channel
        # self.is_labelled_memb = is_labelled_memb
        self.transforms = eval(transforms or "Identity()")  #
        self.suffix = suffix

        # self.size = self.get_raw_size()

    def __getitem__(self, item):
        stack_name = self.embryo_tp_names[item]
        embryo_name,tp_this=stack_name.split('_')[:2]
        nuc_stack_path = os.path.join(self.data_root, embryo_name, 'RawNuc', '{}_{}_rawNuc.nii.gz'.format(embryo_name,tp_this))
        print(stack_name,self.paths_memb[item],nuc_stack_path)

        # Load files with error handling - skip corrupted files instead of crashing
        try:
            raw_memb_nii_arr = nib.load(self.paths_memb[item]).get_fdata()
            raw_nuc_nii_arr = nib.load(nuc_stack_path).get_fdata()
        except Exception as e:
            print(f"\n⚠ ERROR loading file: {e}")
            print(f"  Skipping {stack_name} and continuing...")
            # Return placeholder data that will be skipped in prediction loop
            # Use small dummy tensor to avoid memory issues
            dummy = torch.zeros(2, 64, 64, 64)
            return dummy, torch.tensor([0, 0, 0])  # Signal to skip

        if self.is_input_nuc_channel:
            # todo: use different edt_threshold for raw mem, seg mem, and seg nuc?
            raw_memb, raw_nuc = self.transforms(
                [raw_memb_nii_arr, raw_nuc_nii_arr], stack_name)
            raw_image_2channel = np.stack([raw_memb, raw_nuc],
                                          axis=0)  # [Channel, Height(x), Width(y),Depth(z)] : 2, 205, 285, 134
            x_raw_image = self.volume2tensor(raw_image_2channel, add_channel=False,
                                             dim_order=[0, 3, 1, 2])  # [Channel, Depth, Height, Width]
            # seg_edt_memb_nuc = self.volume2tensor(seg_edt_memb, add_channel=True, dim_order=[2, 0, 1])
            return x_raw_image, raw_memb_nii_arr.shape
        elif not self.is_input_nuc_channel:
            raw_memb = self.transforms([raw_memb_nii_arr], stack_name)
            if isinstance(raw_memb, list):
                raw_memb = raw_memb[0]
            raw_memb = self.volume2tensor(raw_memb, add_channel=True, dim_order=[2, 0, 1])
            return raw_memb, raw_memb_nii_arr.shape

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
        return len(self.embryo_tp_names)

    def __str__(self):
        print(self.embryo_tp_names)
        print('training embryo num: ', len(self.embryo_tp_names))
        # print('labelled dataset shape: ', self.size)
        print('is load nuc: ', self.is_input_nuc_channel)
        return 'Validating data'

    # def get_raw_size(self):
    #     return nib.load(self.paths_memb[0]).get_fdata().shape

    def get_embryo_names(self):
        return self.embryo_tp_names

class Niigz4DRunDataset(Dataset):
    """
    not to include different groundtruth here
    """

    def __init__(self, embryo_names, root="./DataSource/RunningDataset",
                 is_input_nuc_channel=False,
                 transforms=None, suffix="*.nii.gz",
                 timepoints=None,
                 timepoint_min=None,
                 timepoint_max=None):
        """

        :param embryo_names:
        :param root:
        :param for_train:
        :param is_labelled_memb:
        :param transforms:
        :param suffix:
        :param max_times:
        """
        self.raw_images_data_root=root
        self.paths_memb= get_membrane_file_list(root, embryo_names, suffix=suffix)
        if timepoints is not None or timepoint_min is not None or timepoint_max is not None:
            self.paths_memb = _filter_run_paths_by_timepoint(
                self.paths_memb,
                timepoints=timepoints,
                timepoint_min=timepoint_min,
                timepoint_max=timepoint_max,
            )
        # print(self.paths)
        self.embryo_tp_names = [os.path.basename(path).split(".")[0] for path in self.paths_memb]
        self.is_input_nuc_channel = is_input_nuc_channel
        # self.is_labelled_memb = is_labelled_memb
        self.transforms = eval(transforms or "Identity()")  #
        self.suffix = suffix

        # self.size = self.get_raw_size()

    def __getitem__(self, item):
        stack_name = self.embryo_tp_names[item]
        # embryo_name,tp_this=stack_name.split('_')[:2]
        # nuc_stack_path = os.path.join(self.data_root, embryo_name, 'RawNuc', '{}_{}_rawNuc.nii.gz'.format(embryo_name,tp_this))
        # print(stack_name,self.paths_memb[item],nuc_stack_path)
        # raw_memb_nii_arr = nib.load(self.paths_memb[item]).get_fdata()
        # raw_nuc_nii_arr = nib.load(nuc_stack_path).get_fdata()

        embryo_name_this, tp_this = stack_name.split('_')[:2]
        tp_this = int(tp_this)
        # seg memb must exist, otherwise what to train????
        interval_4d = 1
        number_4d = 1

        raw_memb_4d_list_tem = []
        for tp_4d_tem in range(tp_this - number_4d * interval_4d, tp_this + number_4d * interval_4d + 1, interval_4d):
            path_tem_this = os.path.join(self.raw_images_data_root, embryo_name_this, 'RawMemb',
                                         '{}_{}_rawMemb.nii.gz'.format(embryo_name_this, str(tp_4d_tem).zfill(3)))
            if not os.path.exists(path_tem_this):
                raw_memb_4d_list_tem.append(nib_load(os.path.join(self.raw_images_data_root, embryo_name_this, 'RawMemb',
                         '{}_{}_rawMemb.nii.gz'.format(embryo_name_this,str(tp_this).zfill(3)))))
            else:
                raw_memb_4d_list_tem.append(nib_load(path_tem_this))

        # if self.is_input_nuc_channel:
        # todo: use different edt_threshold for raw mem, seg mem, and seg nuc?
        transformed_4D_list = self.transforms(raw_memb_4d_list_tem, stack_name)
        raw_image_4D = np.stack(transformed_4D_list,axis=0)  # [Channel, Height(x), Width(y),Depth(z)] : 2, 205, 285, 134
        x_raw_image = self.volume2tensor(raw_image_4D, add_channel=False,
                                         dim_order=[0, 3, 1, 2])  # [Channel, Depth, Height, Width]
        # seg_edt_memb_nuc = self.volume2tensor(seg_edt_memb, add_channel=True, dim_order=[2, 0, 1])
        return x_raw_image, raw_memb_4d_list_tem[0].shape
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
        return len(self.embryo_tp_names)

    def __str__(self):
        print(self.embryo_tp_names)
        print('training embryo num: ', len(self.embryo_tp_names))
        # print('labelled dataset shape: ', self.size)
        print('is load nuc: ', self.is_input_nuc_channel)
        return 'Validating data'

    # def get_raw_size(self):
    #     return nib.load(self.paths_memb[0]).get_fdata().shape

    def get_embryo_names(self):
        return self.embryo_tp_names
class NiigzTestDataset(Dataset):
    """
    not to include different groundtruth here
    """

    def __init__(self, root="./DataSource/TrainingandEvaluation", mem_edt_threshold=9,
                 is_input_nuc_channel=True,
                 transforms=None, suffix="*.nii.gz"):
        """

        :param membrane_names:
        :param root:
        :param for_train:
        :param is_labelled_memb:
        :param transforms:
        :param suffix:
        :param max_times:
        """
        self.data_root = root
        self.paths_memb = glob.glob(os.path.join(root, '*/RawMemb', suffix))
        self.paths_nuc = glob.glob(os.path.join(root, '*/RawNuc', suffix))

        self.embryos_name_tp = ['_'.join(os.path.basename(path).split(".")[0].split('_')[:2]) for path in
                                self.paths_memb]
        self.is_input_nuc_channel = is_input_nuc_channel
        self.mem_edt_threshold = mem_edt_threshold
        self.transforms = eval(transforms or "Identity()")  #
        self.suffix = suffix

    def __getitem__(self, item):
        middle_path_name = self.paths_memb[item].split('/')[-3]
        embryo_name_tp = self.embryos_name_tp[item]
        # print(self.suffix,'self.suffix is *.nii.gz ',self.suffix is '*.nii.gz')
        if self.suffix == '*.pkl':
            with open(self.paths[item], 'rb') as fp:
                loaded_dict = pickle.load(fp)  # Choose whether to need nucleus stack
        else:
            loaded_dict = {}
        if self.is_input_nuc_channel:
            loaded_dict['raw_memb'] = nib.load(
                os.path.join(self.data_root, middle_path_name, 'RawMemb',
                             '{}_rawMemb.nii.gz'.format(embryo_name_tp))).get_fdata()
            raw_shape = loaded_dict['raw_memb'].shape
            loaded_dict['raw_nuc'] = nib.load(
                os.path.join(self.data_root, middle_path_name, 'RawNuc',
                             '{}_rawNuc.nii.gz'.format(embryo_name_tp))).get_fdata()
            raw_memb, raw_nuc = self.transforms(
                [loaded_dict["raw_memb"], loaded_dict["raw_nuc"]], embryo_name_tp)
            raw_image_2channel = np.stack([raw_memb, raw_nuc],
                                          axis=0)  # [Channel, Height(x), Width(y),Depth(z)] : 2, width, height, depth
            x_raw_image = self.volume2tensor(raw_image_2channel, add_channel=False,
                                             dim_order=[0, 3, 1, 2])  # [Channel, Depth, Height, Width]
            # print('raw_image_2channel  ', type(raw_image_2channel),raw_image_2channel.shape)
            # print('input raw image 2 channel [Channel, Depth, Height, Width] ', type(x_raw_image),x_raw_image.shape)
            # print('labelled image edt [Channel, Depth, Height, Width]',type(seg_edt_memb_nuc),seg_edt_memb_nuc.shape)
            return x_raw_image, raw_shape, middle_path_name
        elif not self.is_input_nuc_channel:
            raw_shape = loaded_dict['raw_memb'].shape
            raw_memb = self.transforms([loaded_dict["raw_memb"]], embryo_name_tp)
            # print(self.transforms)
            # print(raw_mem,seg_mem)
            raw_memb = self.volume2tensor([raw_memb], dim_order=[2, 0, 1])
            return raw_memb, raw_shape, middle_path_name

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
        return len(self.embryos_name_tp)

    def __str__(self):
        print(self.embryos_name_tp)
        print('validating embryo num: ', len(self.embryos_name_tp))
        print('is load nuc: ', self.is_input_nuc_channel)
        return 'Validating data'

    def get_embryo_names(self):
        return self.embryos_name_tp


# =======================================
#  Import membrane datasets for
#  evaluation and validation
# =======================================
class NiigzValidateDataset(Dataset):
    """
    not to include different groundtruth here
    """

    def __init__(self, mem_edt_threshold=None, root="./DataSource/TrainingandEvaluation/evaluation",
                 is_input_nuc_channel=True,
                 transforms=None, suffix="*.nii.gz"):
        """

        :param membrane_names:
        :param root:
        :param for_train:
        :param is_labelled_memb:
        :param transforms:
        :param suffix:
        :param max_times:
        """
        self.data_root = root
        self.paths_memb = glob.glob(os.path.join(root, 'RawMemb', suffix))
        self.paths_nuc = glob.glob(os.path.join(root, 'RawNuc', suffix))
        self.embryos_name_tp = ['_'.join(os.path.basename(path).split(".")[0].split('_')[:2]) for path in
                                self.paths_memb]
        self.is_input_nuc_channel = is_input_nuc_channel
        self.mem_edt_threshold = mem_edt_threshold
        self.transforms = eval(transforms or "Identity()")  #
        self.suffix = suffix

    def __getitem__(self, item):
        embryo_name_tp = self.embryos_name_tp[item]
        loaded_dict = {}
        if self.is_input_nuc_channel:
            loaded_dict['raw_memb'] = nib.load(
                os.path.join(self.data_root, 'RawMemb', '{}_rawMemb.nii.gz'.format(embryo_name_tp))).get_fdata()
            raw_shape = loaded_dict['raw_memb'].shape
            loaded_dict['raw_nuc'] = nib.load(
                os.path.join(self.data_root, 'RawNuc', '{}_rawNuc.nii.gz'.format(embryo_name_tp))).get_fdata()
            # loaded_dict['seg_memb']=loaded_dict['raw_nuc']
            loaded_dict['seg_memb'] = nib.load(
                os.path.join(self.data_root, 'SegMemb', '{}_segMemb.nii.gz'.format(embryo_name_tp))).get_fdata()

            if self.mem_edt_threshold is not None:
                labelled_memb = contour_distance(loaded_dict["seg_memb"], d_threshold=self.mem_edt_threshold)
                raw_memb, raw_nuc, seg_edt_memb = self.transforms(
                    [loaded_dict["raw_memb"], loaded_dict["raw_nuc"], labelled_memb], embryo_name_tp)
            else:
                raw_memb, raw_nuc, seg_edt_memb = self.transforms(
                    [loaded_dict["raw_memb"], loaded_dict["raw_nuc"], loaded_dict['seg_memb']], embryo_name_tp)
            raw_image_2channel = np.stack([raw_memb, raw_nuc],
                                          axis=0)  # [Channel, Height(x), Width(y),Depth(z)] : 2, width, height, depth
            x_raw_image = self.volume2tensor(raw_image_2channel, add_channel=False,
                                             dim_order=[0, 3, 1, 2])  # [Channel, Depth, Height, Width]
            seg_edt_memb = self.volume2tensor(seg_edt_memb, add_channel=True, dim_order=[2, 0, 1])
            # cell_nucleus_number = len(np.unique(
            #     nib_load(os.path.join(self.data_root, 'SegNuc', '{}_segNuc.nii.gz'.format(embryo_name_tp)))))
            # print('raw_image_2channel  ', type(raw_image_2channel),raw_image_2channel.shape)
            # print('input raw image 2 channel [Channel, Depth, Height, Width] ', type(x_raw_image),x_raw_image.shape)
            # print('labelled image edt [Channel, Depth, Height, Width]',type(seg_edt_memb_nuc),seg_edt_memb_nuc.shape)
            return x_raw_image, seg_edt_memb, raw_shape
        elif not self.is_input_nuc_channel:
            if self.mem_edt_threshold:
                # print('--getting edt of raw mem and labeled grouptruth--', item, stack_name)
                labelled_memb = contour_distance(loaded_dict["seg_memb"], d_threshold=self.mem_edt_threshold)
            else:
                labelled_memb = loaded_dict["seg_memb"]
            raw_shape = loaded_dict['raw_memb'].shape
            raw_memb, seg_memb = self.transforms([loaded_dict["raw_memb"], labelled_memb], embryo_name_tp)
            # print(self.transforms)
            # print(raw_mem,seg_mem)
            raw_memb, seg_memb = self.volume2tensor([raw_memb, seg_memb], dim_order=[2, 0, 1])
            return raw_memb, seg_memb, raw_shape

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
        return len(self.embryos_name_tp)

    def __str__(self):
        print(self.embryos_name_tp)
        print('validating embryo num: ', len(self.embryos_name_tp))
        print('is load nuc: ', self.is_input_nuc_channel)
        return 'Validating data'

    def get_embryo_names(self):
        return self.embryos_name_tp


# =======================================
#  Import membrane datasets for training
# =======================================
#   data format: dict([raw_memb, raw_nuc, seg_nuc, 'seg_memb, seg_cell'])
class NiigzTrainDataset(Dataset):
    """
    not to include different groundtruth here
    """

    def __init__(self, root="./DataSource/TrainingandEvaluation/training", mem_edt_threshold=None,
                 is_input_nuc_channel=True,
                 transforms=None, suffix="*.nii.gz"):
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
        self.data_root = root
        self.paths_memb = glob.glob(os.path.join(root, 'RawMemb', suffix))
        self.paths_nuc = glob.glob(os.path.join(root, 'RawNuc', suffix))
        self.embryos_name_tp = ['_'.join(os.path.basename(path).split(".")[0].split('_')[:2]) for path in
                                self.paths_memb]
        self.is_input_nuc_channel = is_input_nuc_channel
        self.mem_edt_threshold = mem_edt_threshold
        self.transforms = eval(transforms or "Identity()")  #
        self.suffix = suffix

    def __getitem__(self, item):
        embryo_name_tp = self.embryos_name_tp[item]
        # print('loading ', self.paths[item])
        # if self.suffix == '*.pkl':
        #     with open(self.paths[item], 'rb') as fp:
        #         loaded_dict = pickle.load(fp)  # Choose whether to need nucleus stack
        # elif self.suffix =='*.nii.gz':
        #     loaded_dict={}
        #     loaded_dict['raw_memb']=nib.load(os.path.join(self.data_root,'RawMemb','{}_rawMemb.nii.gz'.format(embryo_name_tp))).get_fdata()
        #     loaded_dict['raw_nuc']=nib.load(os.path.join(self.data_root,'RawMemb','{}_rawMemb.nii.gz'.format(embryo_name_tp))).get_fdata()
        #     loaded_dict['seg_memb']=nib.load(os.path.join(self.data_root,'SegMemb','{}_segMemb.nii.gz'.format(embryo_name_tp))).get_fdata()
        #     loaded_dict['seg_cell']=nib.load(os.path.join(self.data_root,'SegCell','{}_segCell.nii.gz'.format(embryo_name_tp))).get_fdata()
        #     loaded_dict['seg_nuc']=nib.load(os.path.join(self.data_root,'SegNuc','{}_segNuc.nii.gz'.format(embryo_name_tp))).get_fdata()
        # else:
        loaded_dict = {}

        loaded_dict['raw_memb'] = nib.load(
            os.path.join(self.data_root, 'RawMemb', '{}_rawMemb.nii.gz'.format(embryo_name_tp))).get_fdata()

        loaded_dict['seg_memb'] = nib.load(
            os.path.join(self.data_root, 'SegMemb', '{}_segMemb.nii.gz'.format(embryo_name_tp))).get_fdata()
        # seg memb must exist, otherwise what to train????
        if self.is_input_nuc_channel:

            loaded_dict['raw_nuc'] = nib.load(
                os.path.join(self.data_root, 'RawNuc', '{}_rawNuc.nii.gz'.format(embryo_name_tp))).get_fdata()
            # todo: use different edt_threshold for raw mem, seg mem, and seg nuc?
            if self.mem_edt_threshold is not None:
                labelled_memb = contour_distance(loaded_dict["seg_memb"], d_threshold=self.mem_edt_threshold)
                raw_memb, raw_nuc, seg_edt_memb = self.transforms(
                    [loaded_dict["raw_memb"], loaded_dict["raw_nuc"], labelled_memb], embryo_name_tp)
            else:
                raw_memb, raw_nuc, seg_edt_memb = self.transforms(
                    [loaded_dict["raw_memb"], loaded_dict["raw_nuc"], loaded_dict['seg_memb']], embryo_name_tp)
            raw_image_2channel = np.stack([raw_memb, raw_nuc],
                                          axis=0)  # [Channel, Height(x), Width(y),Depth(z)] : 2, width, height, depth
            x_raw_image = self.volume2tensor(raw_image_2channel, add_channel=False,
                                             dim_order=[0, 3, 1, 2])  # [Channel, Depth, Height, Width]
            seg_edt_memb = self.volume2tensor(seg_edt_memb, add_channel=True, dim_order=[2, 0, 1])
            # print('raw_image_2channel  ', type(raw_image_2channel),raw_image_2channel.shape)
            # print('input raw image 2 channel [Channel, Depth, Height, Width] ', type(x_raw_image),x_raw_image.shape)
            # print('labelled image edt [Channel, Depth, Height, Width]',type(seg_edt_memb_nuc),seg_edt_memb_nuc.shape)
            return x_raw_image, seg_edt_memb

        elif not self.is_input_nuc_channel:
            if self.mem_edt_threshold is not None:
                # print('--getting edt of raw mem and labeled grouptruth--', item, stack_name)
                labelled_memb = contour_distance(loaded_dict["seg_memb"], d_threshold=self.mem_edt_threshold)
            else:
                labelled_memb = loaded_dict["seg_memb"]
            raw_memb, seg_memb = self.transforms([loaded_dict["raw_memb"], labelled_memb], embryo_name_tp)
            # print(self.transforms)
            # print(raw_mem,seg_mem)
            raw_memb, seg_memb = self.volume2tensor([raw_memb, seg_memb], dim_order=[2, 0, 1])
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
        return len(self.embryos_name_tp)

    def __str__(self):
        print(self.embryos_name_tp)
        print('training embryo num: ', len(self.embryos_name_tp))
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
        return self.embryos_name_tp

class Niigz4DTrainDataset(Dataset):
    def __init__(self,
                 manual_seg_memb_data_root=r'/home/cimda/zelinli/CellAtlas/DataSource/TrainingandEvaluation/training',
                 pesudo_seg_memb_data_root="/home/cimda/INNERDisk1/ZELIN_MEMB_DATA/RunningDataset_pesudo_gt_processed",
                 raw_images_data_root=r'/home/cimda/zelinli/CellAtlas/DataSource/RunningDataset',
                 mem_edt_threshold=6,
                 # is_input_nuc_channel=True,
                 transforms=None, suffix="*.nii.gz"):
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
        self.raw_images_data_root = raw_images_data_root
        self.pesudo_seg_memb_data_root = pesudo_seg_memb_data_root
        self.paths_manuals_seg_memb = glob.glob(os.path.join(manual_seg_memb_data_root, 'SegMemb', suffix))
        # embryo_names = os.listdir(pesudo_seg_memb_data_root)
        # paths_pesudo_4d_gt=[]
        self.paths_pesudo_4d_gt=glob.glob(os.path.join(pesudo_seg_memb_data_root, 'EnhancedSegMemb', suffix))
        # self.paths_pesudo_4d_gt = paths_pesudo_4d_gt
        # self.paths_synthesized_seg_memb = paths_manuals_seg_memb + paths_pesudo_seg_memb
        # self.paths_nuc = glob.glob(os.path.join(root, 'RawNuc', suffix))
        # self.manual_len = len(paths_manuals_seg_memb)
        self.embryos_name_tp_manual = ['_'.join(os.path.basename(path).split(".")[0].split('_')[:2]) for path in
                                       self.paths_manuals_seg_memb]
        self.embryos_name_tp_pseudo = ['_'.join(os.path.basename(path).split(".")[0].split('_')[:2]) for path in
                                       self.paths_pesudo_4d_gt]
        # self.is_input_nuc_channel = is_input_nuc_channel
        self.mem_edt_threshold = mem_edt_threshold
        self.transforms = eval(transforms or "Identity()")  #
        self.suffix = suffix

    def __getitem__(self, item):
        # if item < self.manual_len:
        #     gt_this_weight = 1
        # else:
        #     gt_this_weight=0.1
        embryo_name_tp = self.embryos_name_tp_pseudo[item]
        if embryo_name_tp in self.embryos_name_tp_manual:
            gt_this_weight = 1
        else:
            gt_this_weight=0.1
        # print('loading ', self.paths[item])
        loaded_dict = {}
        embryo_name_this,tp_this = embryo_name_tp.split('_')
        tp_this=int(tp_this)
        # seg memb must exist, otherwise what to train????
        interval_4d=1
        number_4d=1

        raw_memb_4d_list_tem=[]
        for tp_4d_tem in range(tp_this-number_4d*interval_4d,tp_this+number_4d*interval_4d+1,interval_4d):
            path_tem_this=os.path.join(self.raw_images_data_root, embryo_name_this, 'RawMemb',
                         '{}_{}_rawMemb.nii.gz'.format(embryo_name_this,str(tp_4d_tem).zfill(3)))

            if not os.path.exists(path_tem_this):
                raw_memb_4d_list_tem.append(nib_load(os.path.join(self.raw_images_data_root, embryo_name_this, 'RawMemb',
                         '{}_{}_rawMemb.nii.gz'.format(embryo_name_this,str(tp_this).zfill(3)))))
            else:
                raw_memb_4d_list_tem.append(nib_load(path_tem_this))
        # raw_memb_4d_list_transformed = self.transforms(raw_memb_4d_list_tem, embryo_name_tp)

        seg_memb_gt_4d_list_tem=[]
        for tp_4d_tem in range(tp_this - number_4d * interval_4d, tp_this + number_4d * interval_4d + 1, interval_4d):
            path_tem_this = os.path.join(self.pesudo_seg_memb_data_root, 'EnhancedSegMemb',
                                         '{}_{}_segMemb.nii.gz'.format(embryo_name_this, str(tp_4d_tem).zfill(3)))
            if not os.path.exists(path_tem_this):
                seg_memb_gt_4d_list_tem.append(contour_distance(nib_load(os.path.join(self.pesudo_seg_memb_data_root, 'EnhancedSegMemb',
                                                              '{}_{}_segMemb.nii.gz'.format(embryo_name_this,
                                                                                            str(tp_this).zfill(3)))),d_threshold=self.mem_edt_threshold))
            else:
                seg_memb_gt_4d_list_tem.append(contour_distance(nib_load(path_tem_this),d_threshold=self.mem_edt_threshold))
        transformed_list = self.transforms(raw_memb_4d_list_tem+seg_memb_gt_4d_list_tem, embryo_name_tp)

        raw_memb_4d_list_transformed=transformed_list[:number_4d*2+1]
        seg_memb_gt_4d_list_transformed=transformed_list[(number_4d*2+1):]

        # seg_memb_gt_4d_list_edt=[]
        # for transformed_gt_arr_raw in seg_memb_gt_4d_list_transformed:
        #     seg_memb_gt_4d_list_edt.append(contour_distance(transformed_gt_arr_raw, d_threshold=self.mem_edt_threshold))

        raw_image_channels = np.stack(raw_memb_4d_list_transformed,
                                      axis=0)  # [Channel, Height(x), Width(y),Depth(z)] : 2, width, height, depth
        x_raw_image = self.volume2tensor(raw_image_channels, add_channel=False,
                                         dim_order=[0, 3, 1, 2])  # [Channel, Depth, Height, Width]

        gt_image_channels = np.stack(seg_memb_gt_4d_list_transformed,
                                      axis=0)  # [Channel, Height(x), Width(y),Depth(z)] : 2, width, height, depth
        seg_edt_memb = self.volume2tensor(gt_image_channels, add_channel=False,
                                         dim_order=[0, 3, 1, 2])  # [Channel, Depth, Height, Width]

        # print('raw_image_2channel  ', type(raw_image_2channel),raw_image_2channel.shape)
        # print('input raw image 2 channel [Channel, Depth, Height, Width] ', type(x_raw_image),x_raw_image.shape)
        # print('labelled image edt [Channel, Depth, Height, Width]',type(seg_edt_memb_nuc),seg_edt_memb_nuc.shape)
        return x_raw_image, seg_edt_memb, gt_this_weight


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
        return len(self.embryos_name_tp_pseudo)

    def __str__(self):
        print(self.embryos_name_tp_pseudo)
        print('training embryo num: ', len(self.embryos_name_tp_pseudo))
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
        return self.embryos_name_tp_pseudo
class NiigzSynthesizedTrainDataset(Dataset):
    def __init__(self,
                 manual_seg_memb_data_root=r'/home/cimda/zelinli/CellAtlas/DataSource/TrainingandEvaluation/training',
                 pesudo_seg_memb_data_root="/home/cimda/INNERDisk1/ZELIN_MEMB_DATA/RunningDataset_pesudo_gt_processed",
                 raw_images_data_root=r'/home/cimda/zelinli/CellAtlas/DataSource/RunningDataset',
                 mem_edt_threshold=None,
                 is_input_nuc_channel=True,
                 transforms=None, suffix="*.nii.gz"):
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
        self.raw_images_data_root = raw_images_data_root
        self.pesudo_seg_memb_data_root = pesudo_seg_memb_data_root
        paths_manuals_seg_memb = glob.glob(os.path.join(manual_seg_memb_data_root, 'SegMemb', suffix))
        paths_pesudo_seg_memb = glob.glob(os.path.join(pesudo_seg_memb_data_root, 'EnhancedSegMemb', suffix))
        self.paths_synthesized_seg_memb = paths_manuals_seg_memb + paths_pesudo_seg_memb
        # self.paths_nuc = glob.glob(os.path.join(root, 'RawNuc', suffix))
        self.manual_len = len(paths_manuals_seg_memb)
        self.embryos_name_tp = ['_'.join(os.path.basename(path).split(".")[0].split('_')[:2]) for path in
                                self.paths_synthesized_seg_memb]
        self.is_input_nuc_channel = is_input_nuc_channel
        self.mem_edt_threshold = mem_edt_threshold
        self.transforms = eval(transforms or "Identity()")  #
        self.suffix = suffix

    def __getitem__(self, item):
        if item < self.manual_len:
            gt_this_weight = 1
        else:
            gt_this_weight=0.1
        embryo_name_tp = self.embryos_name_tp[item]
        # print('loading ', self.paths[item])
        loaded_dict = {}
        embryo_name_this = embryo_name_tp.split('_')[0]
        # seg memb must exist, otherwise what to train????
        if self.is_input_nuc_channel:
            loaded_dict['raw_memb'] = nib.load(
                os.path.join(self.raw_images_data_root, embryo_name_this, 'RawMemb',
                             '{}_rawMemb.nii.gz'.format(embryo_name_tp))).get_fdata()
            loaded_dict['raw_nuc'] = nib.load(
                os.path.join(self.raw_images_data_root, embryo_name_this, 'RawNuc',
                             '{}_rawNuc.nii.gz'.format(embryo_name_tp))).get_fdata()
            loaded_dict['seg_memb'] = nib.load(self.paths_synthesized_seg_memb[item]).get_fdata()
            # todo: use different edt_threshold for raw mem, seg mem, and seg nuc?
            if self.mem_edt_threshold is not None:
                labelled_memb = contour_distance(loaded_dict["seg_memb"], d_threshold=self.mem_edt_threshold)
                raw_memb, raw_nuc, seg_edt_memb = self.transforms(
                    [loaded_dict["raw_memb"], loaded_dict["raw_nuc"], labelled_memb], embryo_name_tp)
            else:
                raw_memb, raw_nuc, seg_edt_memb = self.transforms(
                    [loaded_dict["raw_memb"], loaded_dict["raw_nuc"], loaded_dict['seg_memb']], embryo_name_tp)
            raw_image_2channel = np.stack([raw_memb, raw_nuc],
                                          axis=0)  # [Channel, Height(x), Width(y),Depth(z)] : 2, width, height, depth
            x_raw_image = self.volume2tensor(raw_image_2channel, add_channel=False,
                                             dim_order=[0, 3, 1, 2])  # [Channel, Depth, Height, Width]
            seg_edt_memb = self.volume2tensor(seg_edt_memb, add_channel=True, dim_order=[2, 0, 1])
            # print('raw_image_2channel  ', type(raw_image_2channel),raw_image_2channel.shape)
            # print('input raw image 2 channel [Channel, Depth, Height, Width] ', type(x_raw_image),x_raw_image.shape)
            # print('labelled image edt [Channel, Depth, Height, Width]',type(seg_edt_memb_nuc),seg_edt_memb_nuc.shape)
            return x_raw_image, seg_edt_memb, gt_this_weight

        elif not self.is_input_nuc_channel:
            if self.mem_edt_threshold:
                # print('--getting edt of raw mem and labeled grouptruth--', item, stack_name)
                labelled_memb = contour_distance(loaded_dict["seg_memb"], d_threshold=self.mem_edt_threshold)
            else:
                labelled_memb = loaded_dict["seg_memb"]
            raw_memb, seg_memb = self.transforms([loaded_dict["raw_memb"], labelled_memb], embryo_name_tp)
            # print(self.transforms)
            # print(raw_mem,seg_mem)
            raw_memb, seg_memb = self.volume2tensor([raw_memb, seg_memb], dim_order=[2, 0, 1])
            return raw_memb, seg_memb, gt_this_weight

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
        return len(self.embryos_name_tp)

    def __str__(self):
        print(self.embryos_name_tp)
        print('training embryo num: ', len(self.embryos_name_tp))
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
        return self.embryos_name_tp


class NiigzMembraneEnhancementDataset(Dataset):
    """
    not to include different groundtruth here
    """

    def __init__(self, datasource_root,
                 seg_membrane_input_root, mem_edt_threshold=None,
                 is_input_nuc_channel=True,
                 transforms=None, suffix="*.nii.gz"):
        """

        :param membrane_names:
        :param datasource_root:
        :param for_train:
        :param is_labelled_memb:
        :param transforms:
        :param suffix:
        :param max_times:
        """
        # if membrane_names is None:
        #     membrane_names = [name for name in os.listdir(root) if os.path.isdir(os.path.join(root, name))]
        # no seg nuc now
        self.datasource_root = datasource_root
        self.data_seg_membrane_root = seg_membrane_input_root
        self.paths_memb = glob.glob(os.path.join(datasource_root, 'RawMemb', suffix))
        self.embryos_name_tp = ['_'.join(os.path.basename(path).split(".")[0].split('_')[:2]) for path in
                                self.paths_memb]
        self.is_input_nuc_channel = is_input_nuc_channel
        self.mem_edt_threshold = mem_edt_threshold
        self.transforms = eval(transforms or "Identity()")  #
        self.suffix = suffix

    def __getitem__(self, item):
        embryo_name_tp = self.embryos_name_tp[item]

        loaded_dict = {}
        loaded_dict['seg_memb'] = nib.load(
            os.path.join(self.datasource_root, 'SegMemb', '{}_segMemb.nii.gz'.format(embryo_name_tp))).get_fdata()
        loaded_dict['raw_seg_memb'] = nib.load(
            os.path.join(self.data_seg_membrane_root, '{}_segMemb.nii.gz'.format(embryo_name_tp))).get_fdata()
        loaded_dict['raw_memb'] = nib.load(
            os.path.join(self.datasource_root, 'RawMemb', '{}_rawMemb.nii.gz'.format(embryo_name_tp))).get_fdata()
        raw_image_shape = loaded_dict['raw_memb'].shape
        # todo: use different edt_threshold for raw mem, seg mem, and seg nuc?
        if self.mem_edt_threshold is not None:
            labelled_memb = contour_distance(loaded_dict["seg_memb"], d_threshold=self.mem_edt_threshold)
        else:
            labelled_memb = loaded_dict['seg_memb']
        raw_seg_memb, raw_memb, gt_seg_memb = self.transforms(
            [loaded_dict["raw_seg_memb"], loaded_dict['raw_memb'], labelled_memb], embryo_name_tp, 2)
        raw_image_2channel = np.stack([raw_seg_memb, raw_memb], axis=0)
        x_raw_image = self.volume2tensor(raw_image_2channel, add_channel=False,
                                         dim_order=[0, 3, 1, 2])  # [Channel, Depth, Height, Width]
        seg_edt_memb = self.volume2tensor(gt_seg_memb, add_channel=True, dim_order=[2, 0, 1])

        cell_nucleus_number = len(np.unique(
            nib_load(os.path.join(self.datasource_root, 'SegNuc', '{}_segNuc.nii.gz'.format(embryo_name_tp)))))
        # print(cell_nucleus_number)
        return x_raw_image, seg_edt_memb, raw_image_shape, os.path.join(self.datasource_root, 'SegMembEDTPD',
                                                                        '{}.npy'.format(
                                                                            embryo_name_tp)), cell_nucleus_number

    def volume2tensor(self, volumes0, add_channel=True, dim_order=None):

        '''

        :param volumes0: raw_memb, seg_memb, raw_nuc, seg_nuc
        :param dim_order:
        :return:
        '''
        volumes = volumes0 if isinstance(volumes0, list) else [volumes0]
        outputs = []
        # print(volumes)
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
        return len(self.embryos_name_tp)

    def __str__(self):
        print(self.embryos_name_tp)
        print('training embryo num: ', len(self.embryos_name_tp))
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
        return self.embryos_name_tp


# =======================================
#  Import membrane datasets
# =======================================
#   data format: dict([raw_memb, raw_nuc, seg_nuc, 'seg_memb, seg_cell'])
class MemNucEdtTrainDataset(NiigzTrainDataset):
    """
    include different groundtruth here
    """

    def __init__(self, membrane_names, mem_edt_threshold, root="DataSource", for_train=True, nuc_edt_threshold=15,
                 is_input_pixel_to_nuc_dis=False,
                 transforms=None, suffix="*.pkl", max_times=None):
        super().__init__(membrane_names, root, for_train, mem_edt_threshold, transforms, suffix, max_times,
                         is_input_pixel_to_nuc_dis)
        self.nuc_edt_threshold = nuc_edt_threshold

    def __getitem__(self, item):
        stack_name = self.embryos_name_tp[item]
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
