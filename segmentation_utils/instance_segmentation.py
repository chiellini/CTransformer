# importing others' packages
import os
import glob
from tqdm import tqdm
import multiprocessing as mp

# importing users' package
from .ProcessLib import segment_membrane, get_eggshell


def validate_membrane2cell(args):
    '''

    :param args: transform binary membrane to separate regions using multiple processes
    :return:
    '''
    # for embryo_name in args
    if args.get('train_transforms',None) is not None:
        # for validation during training
        file_names = glob.glob(os.path.join('./OutputData', args.net + '_validating', 'SegMemb','*segMemb.nii.gz'))
        print(file_names)
    else:
        pass
        # todo: for automatically segmentation
    # embryo_average_mask = get_eggshell(raw_image_dir=args.validate_data_path,wide_type_embryo_names=embryo_names)
    embryo_average_mask = None
    parameters = []
    for file_name in file_names:
        # parameters.append([embryo_name, file_name, embryo_average_mask, args.is_nuc_labelled,args.get('mem_edt_threshold', None),args.predict_data_path])
        parameters.append([None, file_name, embryo_average_mask, args])

        # segment_membrane([embryo_name, file_name, embryo_mask])
    mp_cpu_num = int(mp.cpu_count() / 4)
    print('all cpu process is ', mp.cpu_count(), 'we created ', mp_cpu_num)
    mpPool = mp.Pool(mp_cpu_num)
    for _ in tqdm(mpPool.imap_unordered(segment_membrane, parameters), total=len(parameters),
                  desc="{} membrane --> cell, all cpu process is {}, we created {}".format('validating embryo',
                                                                                           str(mp.cpu_count()),
                                                                                           str(mp_cpu_num))):
        pass

def test_membrane2cell(args):
    '''

    :param args: transform binary membrane to separate regions using multiple processes
    :return:
    '''
    for embryo_name in args.predicting_embryos:
        # embryo_average_mask = get_eggshell(raw_image_dir=args.validate_data_path, wide_type_embryo_names=args.predicting_embryos)
        embryo_average_mask = None
        file_names = glob.glob(os.path.join('./OutputData', args.net + '_testing', embryo_name, "SegMemb", '*.nii.gz'))
        parameters = []
        for file_name in file_names:
            # parameters.append([embryo_name, file_name, embryo_average_mask, args.is_nuc_labelled,args.get('mem_edt_threshold', None),args.predict_data_path])
            parameters.append([embryo_name, file_name, embryo_average_mask, args])

            # segment_membrane([embryo_name, file_name, embryo_mask])
        mp_cpu_num=int(mp.cpu_count()/4)
        print('all cpu process is ',mp.cpu_count(),'we created ',mp_cpu_num)
        mpPool = mp.Pool(mp_cpu_num)
        for _ in tqdm(mpPool.imap_unordered(segment_membrane, parameters), total=len(parameters),
                      desc="{} membrane --> cell, all cpu process is {}, we created {}".format(embryo_name,str(mp.cpu_count()),str(mp_cpu_num))):
            pass

# def combine_cells(args):
#     combine_division(args.test_embryos, args.max_times, overwrite=False)
