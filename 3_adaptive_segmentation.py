#  import dependency library
import argparse
import os
import subprocess
import sys

import yaml

#  import user's library
import para_config.parser as parser_pack
from segmentation_utils.adaptive_mixing import mix_adaptive_seg_memb
from segmentation_utils.instance_segmentation import validate_test_evaluate_membrane2cell

path = os.path.dirname(__file__)

this_parameters = argparse.ArgumentParser()
this_parameters.add_argument('-cfg', '--cfg', default='PREDICTION', required=True, type=str,
                             help='Your detailed configuration of the adaptive prediction')
this_parameters.add_argument('-gpu', '--gpu', default='0', type=str,
                             help='support one GPU & multiple GPUs.')
this_parameters.add_argument('--logging_suffix', default='adaptive', type=str, help='logging')
this_parameters.add_argument('--mix_only', action='store_true',
                             help='skip model prediction and membrane2cell; only mix existing SegMemb outputs')
this_parameters.add_argument('--skip_predictions', action='store_true',
                             help='skip DMFNet/TUNETr prediction and mix existing SegMemb outputs')
this_parameters.add_argument('--skip_cell', action='store_true',
                             help='skip membrane2cell after adaptive membrane mixing')


def _resolve_cfg_path(cfg):
    if os.path.isfile(cfg):
        return os.path.abspath(cfg)
    repo_relative_path = os.path.join(path, cfg)
    if os.path.isfile(repo_relative_path):
        return os.path.abspath(repo_relative_path)
    cfg_name = os.path.basename(cfg if cfg.endswith('.yaml') else cfg + '.yaml')
    cfg_path = os.path.join(path, 'para_config', cfg_name)
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError('Cannot find config {}'.format(cfg))
    return os.path.abspath(cfg_path)


def _resolve_repo_path(value):
    if value is None:
        return None
    value = os.fspath(value)
    if os.path.isabs(value):
        return value
    return os.path.abspath(os.path.join(path, value))


def _get(args, key, default=None):
    value = args.get(key, default)
    if value == '':
        return default
    return value


def _as_plain_dict(cfg):
    if isinstance(cfg, dict):
        return {key: _as_plain_dict(value) for key, value in cfg.items()}
    if isinstance(cfg, list):
        return [_as_plain_dict(value) for value in cfg]
    if isinstance(cfg, tuple):
        return str(tuple(cfg))
    return cfg


def _min_optional(a, b):
    values = [v for v in (a, b) if v is not None]
    if not values:
        return None
    return min(int(v) for v in values)


def _max_optional(a, b):
    values = [v for v in (a, b) if v is not None]
    if not values:
        return None
    return max(int(v) for v in values)


def _source_timepoint_ranges(integrated_args):
    adaptive_policy = str(_get(integrated_args, 'adaptive_policy', 'timepoint')).lower()
    run_min = _get(integrated_args, 'run_timepoint_min', None)
    run_max = _get(integrated_args, 'run_timepoint_max', None)
    if adaptive_policy in ('output_score', 'score', 'quality', 'auto'):
        return {
            'dmfnet_min': run_min,
            'dmfnet_max': run_max,
            'tunetr_min': run_min,
            'tunetr_max': run_max,
        }

    blend_start = int(_get(integrated_args, 'blend_start', 100))
    blend_end = int(_get(integrated_args, 'blend_end', blend_start))
    if blend_end < blend_start:
        raise ValueError('blend_end ({}) must be >= blend_start ({})'.format(blend_end, blend_start))

    dmfnet_max = blend_end - 1
    tunetr_min = blend_start if blend_start == blend_end else blend_start + 1

    return {
        'dmfnet_min': run_min,
        'dmfnet_max': _min_optional(run_max, dmfnet_max),
        'tunetr_min': _max_optional(run_min, tunetr_min),
        'tunetr_max': run_max,
    }


def _write_generated_cfg(source_cfg_path, generated_cfg_path, output_data_path,
                         timepoint_min, timepoint_max, integrated_args):
    source_cfg = parser_pack.load(source_cfg_path)
    source_cfg['output_data_path'] = output_data_path
    source_cfg['is_predict_memb'] = True
    source_cfg['is_segment_cell'] = False
    source_cfg['workflow_step'] = '3_RUN'
    source_cfg['run_timepoint_min'] = timepoint_min
    source_cfg['run_timepoint_max'] = timepoint_max

    if _get(integrated_args, 'running_embryo_names', None):
        source_cfg['running_embryo_names'] = integrated_args.running_embryo_names
    if _get(integrated_args, 'run_data_path', None):
        source_cfg['run_data_path'] = integrated_args.run_data_path

    generated_cfg_dir = os.path.dirname(generated_cfg_path)
    if generated_cfg_dir and not os.path.isdir(generated_cfg_dir):
        os.makedirs(generated_cfg_dir)
    with open(generated_cfg_path, 'w') as cfg_file:
        yaml.dump(_as_plain_dict(source_cfg), cfg_file, default_flow_style=False, sort_keys=False)


def _run_prediction_cfg(cfg_path, gpu_arg, python_bin):
    command = [
        python_bin,
        os.path.join(path, '3_run_segmentation.py'),
        '-cfg',
        cfg_path,
        '-gpu',
        gpu_arg,
    ]
    print('Running:', ' '.join(command))
    completed = subprocess.run(command, cwd=path, check=False)
    if completed.returncode != 0:
        raise RuntimeError('Prediction command failed with return code {}: {}'.format(
            completed.returncode, ' '.join(command)))


def _run_cellpose3d_prediction_cfg(cfg_path, source_root, timepoint_min, timepoint_max,
                                   integrated_args, gpu_arg, python_bin):
    if timepoint_min is not None and timepoint_max is not None and int(timepoint_min) > int(timepoint_max):
        print('Skipping cellpose3d source prediction: empty timepoint range {}-{}'.format(
            timepoint_min, timepoint_max))
        return

    command = [
        python_bin,
        os.path.join(path, 'run_cellpose3d_adaptive.py'),
        '-cfg',
        cfg_path,
        '-gpu',
        gpu_arg,
        '--output_data_path',
        source_root,
    ]
    if _get(integrated_args, 'running_embryo_names', None):
        embryo_names = _get(integrated_args, 'running_embryo_names')
        if isinstance(embryo_names, (list, tuple)):
            embryo_names = ','.join(str(name) for name in embryo_names)
        command.extend(['--embryo_names', str(embryo_names)])
    if _get(integrated_args, 'run_data_path', None):
        command.extend(['--run_data_path', str(integrated_args.run_data_path)])
    if timepoint_min is not None:
        command.extend(['--run_timepoint_min', str(timepoint_min)])
    if timepoint_max is not None:
        command.extend(['--run_timepoint_max', str(timepoint_max)])

    print('Running Cellpose3D adaptive source:', ' '.join(command))
    completed = subprocess.run(command, cwd=path, check=False)
    if completed.returncode != 0:
        raise RuntimeError('Cellpose3D source command failed with return code {}: {}'.format(
            completed.returncode, ' '.join(command)))


def _prepare_and_run_source_prediction(source_name, source_cfg_key,
                                       source_root, timepoint_min, timepoint_max,
                                       integrated_args, gpu_arg, python_bin):
    source_cfg_value = _get(integrated_args, source_cfg_key, None)
    if not source_cfg_value:
        raise ValueError('Missing `{}` in adaptive config'.format(source_cfg_key))
    _prepare_and_run_source_prediction_from_cfg(
        source_name=source_name,
        source_cfg_value=source_cfg_value,
        source_root=source_root,
        timepoint_min=timepoint_min,
        timepoint_max=timepoint_max,
        integrated_args=integrated_args,
        gpu_arg=gpu_arg,
        python_bin=python_bin,
    )


def _prepare_and_run_source_prediction_from_cfg(source_name, source_cfg_value,
                                                source_root, timepoint_min, timepoint_max,
                                                integrated_args, gpu_arg, python_bin):
    if timepoint_min is not None and timepoint_max is not None and int(timepoint_min) > int(timepoint_max):
        print('Skipping {} source prediction: empty timepoint range {}-{}'.format(
            source_name, timepoint_min, timepoint_max))
        return

    source_cfg_path = _resolve_cfg_path(source_cfg_value)

    generated_cfg_root = _resolve_repo_path(_get(
        integrated_args,
        'adaptive_generated_cfg_path',
        os.path.join(_get(integrated_args, 'output_data_path'), '_adaptive_generated_configs')
    ))
    generated_cfg_path = os.path.join(
        generated_cfg_root,
        '{}_{}.yaml'.format(os.path.splitext(os.path.basename(source_cfg_path))[0], source_name)
    )
    _write_generated_cfg(
        source_cfg_path,
        generated_cfg_path,
        source_root,
        timepoint_min,
        timepoint_max,
        integrated_args,
    )
    print('Generated {} source config: {}'.format(source_name, generated_cfg_path))
    _run_prediction_cfg(generated_cfg_path, gpu_arg, python_bin)


def _get_source_item(source, key, default=None):
    if hasattr(source, 'get'):
        return source.get(key, default)
    return getattr(source, key, default)


def _adaptive_source_name(source, index):
    source_name = _get_source_item(source, 'name', None)
    if not source_name:
        raise ValueError('adaptive_sources[{}] is missing `name`'.format(index))
    return str(source_name)


def _adaptive_source_cfg(source, source_name):
    source_cfg = _get_source_item(source, 'cfg', None)
    if not source_cfg:
        source_cfg = _get_source_item(source, 'source_cfg', None)
    if not source_cfg:
        raise ValueError('adaptive source `{}` is missing `cfg`'.format(source_name))
    return source_cfg


def _adaptive_source_runner(source):
    runner = _get_source_item(source, 'runner', None)
    if not runner:
        runner = _get_source_item(source, 'type', 'segmemb')
    return str(runner).lower()


def _adaptive_source_output_root(source, source_name, output_root):
    source_root = _get_source_item(source, 'output_data_path', None)
    if not source_root:
        source_root = os.path.join(output_root, '_adaptive_sources', source_name)
    return _resolve_repo_path(source_root)


def _adaptive_source_timepoint_range(source, integrated_args):
    timepoint_min = _get_source_item(source, 'run_timepoint_min', None)
    if timepoint_min is None:
        timepoint_min = _get_source_item(source, 'timepoint_min', None)
    if timepoint_min is None:
        timepoint_min = _get(integrated_args, 'run_timepoint_min', None)

    timepoint_max = _get_source_item(source, 'run_timepoint_max', None)
    if timepoint_max is None:
        timepoint_max = _get_source_item(source, 'timepoint_max', None)
    if timepoint_max is None:
        timepoint_max = _get(integrated_args, 'run_timepoint_max', None)
    return timepoint_min, timepoint_max


def _prepare_multi_source_roots(adaptive_sources, output_root):
    source_roots = []
    for index, source in enumerate(adaptive_sources):
        source_name = _adaptive_source_name(source, index)
        source_roots.append({
            'name': source_name,
            'root': _adaptive_source_output_root(source, source_name, output_root),
        })
    return source_roots


def _run_multi_source_predictions(adaptive_sources, output_root, integrated_args, gpu_arg, python_bin):
    for index, source in enumerate(adaptive_sources):
        source_name = _adaptive_source_name(source, index)
        source_cfg = _adaptive_source_cfg(source, source_name)
        source_root = _adaptive_source_output_root(source, source_name, output_root)
        timepoint_min, timepoint_max = _adaptive_source_timepoint_range(source, integrated_args)
        runner = _adaptive_source_runner(source)
        if runner in ('segmemb', '3_run', '3_run_segmentation', 'ctransformer'):
            _prepare_and_run_source_prediction_from_cfg(
                source_name=source_name,
                source_cfg_value=source_cfg,
                source_root=source_root,
                timepoint_min=timepoint_min,
                timepoint_max=timepoint_max,
                integrated_args=integrated_args,
                gpu_arg=gpu_arg,
                python_bin=python_bin,
            )
        elif runner in ('cellpose3d', 'cellpose'):
            _run_cellpose3d_prediction_cfg(
                cfg_path=_resolve_cfg_path(source_cfg),
                source_root=source_root,
                timepoint_min=timepoint_min,
                timepoint_max=timepoint_max,
                integrated_args=integrated_args,
                gpu_arg=gpu_arg,
                python_bin=python_bin,
            )
        else:
            raise ValueError('Unsupported adaptive source runner `{}` for `{}`'.format(
                runner, source_name))


def main():
    args = this_parameters.parse_args()
    integrated_args = parser_pack.ParserUse(args.cfg, log=args.logging_suffix).add_args(args)

    output_root = _resolve_repo_path(_get(integrated_args, 'output_data_path', None))
    if not output_root:
        raise ValueError('Missing `output_data_path` in adaptive config')

    adaptive_sources = _get(integrated_args, 'adaptive_sources', None)
    source_roots = None
    source_names = None
    dmfnet_root = None
    tunetr_root = None

    run_predictions = bool(_get(integrated_args, 'run_predictions', True))
    if args.mix_only or args.skip_predictions:
        run_predictions = False

    python_bin = _get(integrated_args, 'python_bin', sys.executable)
    if adaptive_sources:
        source_roots = _prepare_multi_source_roots(adaptive_sources, output_root)
        source_names = [source['name'] for source in source_roots]
        if run_predictions:
            _run_multi_source_predictions(
                adaptive_sources=adaptive_sources,
                output_root=output_root,
                integrated_args=integrated_args,
                gpu_arg=args.gpu,
                python_bin=python_bin,
            )
    else:
        dmfnet_root = _resolve_repo_path(_get(
            integrated_args,
            'dmfnet_output_data_path',
            os.path.join(output_root, '_adaptive_sources', 'DMFNet')
        ))
        tunetr_root = _resolve_repo_path(_get(
            integrated_args,
            'tunetr_output_data_path',
            os.path.join(output_root, '_adaptive_sources', 'TUNETr')
        ))

        if run_predictions:
            source_ranges = _source_timepoint_ranges(integrated_args)
            _prepare_and_run_source_prediction(
                source_name='dmfnet',
                source_cfg_key='dmfnet_cfg',
                source_root=dmfnet_root,
                timepoint_min=source_ranges['dmfnet_min'],
                timepoint_max=source_ranges['dmfnet_max'],
                integrated_args=integrated_args,
                gpu_arg=args.gpu,
                python_bin=python_bin,
            )
            _prepare_and_run_source_prediction(
                source_name='tunetr',
                source_cfg_key='tunetr_cfg',
                source_root=tunetr_root,
                timepoint_min=source_ranges['tunetr_min'],
                timepoint_max=source_ranges['tunetr_max'],
                integrated_args=integrated_args,
                gpu_arg=args.gpu,
                python_bin=python_bin,
            )

    decision_csv_path = _resolve_repo_path(_get(
        integrated_args,
        'adaptive_decision_csv_path',
        os.path.join(output_root, 'adaptive_decisions.csv')
    ))
    summary = mix_adaptive_seg_memb(
        dmfnet_root=dmfnet_root,
        tunetr_root=tunetr_root,
        output_root=output_root,
        embryo_names=_get(integrated_args, 'running_embryo_names', None),
        blend_start=_get(integrated_args, 'blend_start', 100),
        blend_end=_get(integrated_args, 'blend_end', _get(integrated_args, 'blend_start', 100)),
        decision_csv_path=decision_csv_path,
        timepoint_min=_get(integrated_args, 'run_timepoint_min', None),
        timepoint_max=_get(integrated_args, 'run_timepoint_max', None),
        allow_single_source_blend_fallback=bool(_get(
            integrated_args,
            'allow_single_source_blend_fallback',
            False
        )),
        adaptive_policy=_get(integrated_args, 'adaptive_policy', 'timepoint'),
        run_data_path=_resolve_repo_path(_get(integrated_args, 'run_data_path', None)),
        quality_args=integrated_args,
        source_roots=source_roots,
        source_names=source_names,
    )
    print('Adaptive membrane mixing summary:', summary)

    run_cell = bool(_get(integrated_args, 'is_segment_cell', False))
    if args.mix_only or args.skip_cell:
        run_cell = False
    if run_cell:
        integrated_args.output_data_path = output_root
        integrated_args.workflow_step = '3_RUN'
        validate_test_evaluate_membrane2cell(integrated_args)


if __name__ == '__main__':
    main()
