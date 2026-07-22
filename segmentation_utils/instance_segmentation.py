# importing others' packages
import os
import glob

from tqdm import tqdm
import multiprocessing as mp

# importing users' package
from .ProcessLib import instance_segmentation_watershed,get_eggshell


def _safe_instance_segmentation_watershed(para):
    try:
        return instance_segmentation_watershed(para)
    except Exception as e:
        seg_memb_path = para[1] if len(para) > 1 else "UNKNOWN_SEGMENTATION_FILE"
        print(f"Skip membrane2cell due to error on {seg_memb_path}: {e}")
        return None


def _run_instance_segmentation_batch(file_names, saving_segCell_path, integrated_args, desc_name):
    if not file_names:
        print("Skip membrane2cell: no membrane files found for", desc_name)
        return

    skip_existing = bool(integrated_args.get('skip_existing_segcell', False))
    if skip_existing:
        pending_file_names = []
        skipped_existing = 0
        for file_name in file_names:
            embryo_name, tp = os.path.basename(file_name).split('_')[:2]
            expected_segcell_path = os.path.join(saving_segCell_path, embryo_name + '_' + tp + '_segCell.nii.gz')
            if os.path.exists(expected_segcell_path):
                skipped_existing += 1
            else:
                pending_file_names.append(file_name)
        if skipped_existing:
            print('Skip existing SegCell files for', desc_name, ':', skipped_existing)
        file_names = pending_file_names
        if not file_names:
            print("Skip membrane2cell: all SegCell files already exist for", desc_name)
            return

    embryo_egg_edge = None
    parameters = []
    for file_name in file_names:
        parameters.append([saving_segCell_path, file_name, embryo_egg_edge, integrated_args])

    worker_limit = integrated_args.get('membrane2cell_workers', None)
    if worker_limit is None:
        worker_limit = int(mp.cpu_count() / 2)
    worker_limit = max(1, int(worker_limit))
    mp_cpu_num = max(1, min(len(parameters), worker_limit))
    print('all cpu process is ', mp.cpu_count(), 'we created ', mp_cpu_num)
    with mp.Pool(mp_cpu_num) as mpPool:
        for _ in tqdm(mpPool.imap_unordered(_safe_instance_segmentation_watershed, parameters), total=len(parameters),
                      desc="{} membrane --> cell, all cpu process is {}, we created {}".format(
                          desc_name, str(mp.cpu_count()), str(mp_cpu_num))):
            pass


def validate_test_evaluate_membrane2cell(integrated_args):
    '''

    :param integrated_args: transform binary membrane to separate regions using multiple processes
    :return:
    '''
    workflow_step = integrated_args.get('workflow_step', None)
    saving_segCell_path = None
    if workflow_step == '2_VALIDATE':
        # for validation during training
        file_names = glob.glob(os.path.join('./OutputData', integrated_args.net + '_validating', 'SegMemb', '*segMemb.nii.gz'))
        saving_segCell_path=os.path.join('./OutputData', integrated_args.net + '_validating', 'SegCell')
        _run_instance_segmentation_batch(file_names, saving_segCell_path, integrated_args, 'validating embryo')
        return

    elif workflow_step == '3_TEST':
        # Test mode may produce both training/evaluation subsets; process both.
        for sub_folder in ['training', 'evaluation']:
            file_names = glob.glob(
                os.path.join('./OutputData', integrated_args.net + '_testing', sub_folder, '*segMemb.nii.gz')
            )
            saving_segCell_path = os.path.join('./OutputData', integrated_args.net + '_testing', sub_folder)
            _run_instance_segmentation_batch(
                file_names, saving_segCell_path, integrated_args, '{} subset'.format(sub_folder)
            )
        return

    elif workflow_step == '5_FINAL_EVALUATE':
        # for validation during training
        file_names = glob.glob(os.path.join('./OutputData', integrated_args.net + '_final_evaluating', 'SegMemb', '*segMemb.nii.gz'))
        saving_segCell_path=os.path.join('./OutputData', integrated_args.net + '_final_evaluating', 'SegCell')
        _run_instance_segmentation_batch(file_names, saving_segCell_path, integrated_args, 'final evaluating')
        return
    elif workflow_step == '5_TopologyConstraint_VALIDATE':
        # for validation during training
        file_names = glob.glob(os.path.join('./OutputData', integrated_args.net + '_topology_valuating', 'SegMemb', '*segMemb_topo.nii.gz'))
        saving_segCell_path=os.path.join('./OutputData', integrated_args.net + '_topology_valuating', 'SegCell')
        _run_instance_segmentation_batch(file_names, saving_segCell_path, integrated_args, 'topology validating')
        return


    # for automatically segmentation
    if workflow_step == '3_RUN':
        # for validation during training
        is_4d_all_outputs = (
            integrated_args.get('is_4D', False)
            and str(integrated_args.get('four_d_output_mode', 'all')).lower() == 'all'
        )
        if is_4d_all_outputs:
            for sub_embryo_folder in integrated_args.running_embryo_names:
                raw_file_names = glob.glob(
                    os.path.join(integrated_args.run_data_path, sub_embryo_folder, 'RawMemb', '*rawMemb.nii.gz'))
                saving_segCell_path = os.path.join(integrated_args.output_data_path, sub_embryo_folder, 'SegCell')
                # file_names=file_names+file_names_this

                _run_instance_segmentation_batch(
                    raw_file_names, saving_segCell_path, integrated_args, '{} (4D run)'.format(sub_embryo_folder)
                )

        else:
            for sub_embryo_folder in integrated_args.running_embryo_names:
                file_names = glob.glob(
                    os.path.join(integrated_args.output_data_path, sub_embryo_folder,'SegMemb', '*segMemb.nii.gz'))
                saving_segCell_path = os.path.join(integrated_args.output_data_path, sub_embryo_folder,'SegCell')
                # file_names=file_names+file_names_this

                _run_instance_segmentation_batch(
                    file_names, saving_segCell_path, integrated_args, '{} (run)'.format(sub_embryo_folder)
                )
    else:
        raise ValueError("Unsupported workflow_step `{}` for membrane2cell.".format(workflow_step))

def run_membrane2cell(args):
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
        for _ in tqdm(mpPool.imap_unordered(instance_segmentation_watershed, parameters), total=len(parameters),
                      desc="{} membrane --> cell, all cpu process is {}, we created {}".format(embryo_name,str(mp.cpu_count()),str(mp_cpu_num))):
            pass


