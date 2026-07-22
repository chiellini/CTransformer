# Revision Command Log

- generated_utc: 2026-06-22T04:32:59.714758+00:00
- repo_root: /home/zelinli6/CellAtlas
- branch: revision/ctransformer-20260620
- commit: 6f72507ecb0ffb8aa76cd03504fa516e4c77580e
- python_executable: /home/zelinli6/CellAtlas/.conda/bin/python
- generation_command: revision_scripts/generate_generality_revision_pack.py --repo-root . --overwrite --skip-hd --skip-instance-overlap

## Package Versions

- numpy: 1.24.3
- pandas: 1.5.2
- scipy: 1.10.0
- nibabel: 5.0.1
- matplotlib: 3.7.0
- PyYAML: 6.0
- scikit-image: 0.16.2
- tifffile: 2024.8.30

## Configs And Seeds

- CTransformer_iTUNETr: config=para_config/3_TUNETr_running_iTUNETr.yaml; seed=1024; net=SwinUNETR; checkpoint=ckpts/iTUNETr_1_20231128/model_topoloss_6000_best_iTUNETr.pth; output=OutputData/iTUNETr_validating
- CTransformer_sTUNETr_self_seeding: config=para_config/3_TUNETr_running_sTUNETr.yaml; seed=1024; net=SwinUNETR; checkpoint=ckpts/sTUNETr_1_20240203/model_epoch_1000_edt6_sTUNETr.pth; output=OutputData/SelfSeeding_sTUNETr_validating
- CTransformer_pred_nucleus: config=para_config/3_TUNETr_running_sTUNETr.yaml; seed=1024; net=SwinUNETR; checkpoint=ckpts/sTUNETr_1_20240203/model_epoch_1000_edt6_sTUNETr.pth; output=OutputData/PredNuc_TUNETr_validating
- CTransformer_pred_nucleus_localmin: config=para_config/3_TUNETr_running_sTUNETr.yaml; seed=1024; net=SwinUNETR; checkpoint=ckpts/sTUNETr_1_20240203/model_epoch_1000_edt6_sTUNETr.pth; output=OutputData/PredNucandLocalmin_validating
- CTransformer_gt_nucleus: config=para_config/3_TUNETr_running_sTUNETr.yaml; seed=1024; net=SwinUNETR; checkpoint=ckpts/sTUNETr_1_20240203/model_epoch_1000_edt6_sTUNETr.pth; output=OutputData/GTNuc_sTUNETr_validating
- CTransformer_without_nucleus: config=para_config/3_TUNETr_running_new6.yaml; seed=1024; net=SwinUNETR; checkpoint=ckpts/sTUNETr_1_20240203/model_epoch_960_edt9_sTUNETr.pth; output=OutputData/TUNETr_without_nucleus_validating
- 3DUNet_existing_UNet: config=para_config/2_3DUNet_VALIDATE.yaml; seed=1024; net=UNet; checkpoint=ckpts/3DUNet_1_20230904/model_epoch_4700_best.pth; output=OutputData/UNet_validating
- VNet: config=para_config/2_VNet_VALIDATE.yaml; seed=1024; net=VNet; checkpoint=ckpts/VNet_1_20230904/model_epoch_5000_best.pth; output=OutputData/VNet_validating
- SwinUNETR_original: config=para_config/2_OriginalSwinUNETR_VALIDATE.yaml; seed=1024; net=OriginalSwinUNETR; checkpoint=ckpts/OriginalSwinUNETR_1_20230913/model_epoch_4900_best.pth; output=OutputData/OriginalSwinUNETR_validating
- SwinUNETR: config=para_config/2_TUNETr_VALIDATE.yaml; seed=1024; net=SwinUNETR; checkpoint=ckpts/SwinUNETR_1_20230904/model_epoch_5000_best.pth; output=OutputData/SwinUNETR_validating
- UNETR: config=para_config/2_UNETR_VALIDATE.yaml; seed=1024; net=UNETR; checkpoint=ckpts/UNETR_1_20230913/model_epoch_3400_best.pth; output=OutputData/UNETR_validating
- CShaperPP: config=para_config/3_CSHAPERPP_running.yaml; seed=1024; net=DMFNet; checkpoint=ckpts/DMFNet_1_20230904/model_epoch_5000_best.pth; output=OutputData/CShaper++_validating
- StarDist3D: config=baseline_configs/stardist3d_eval.yaml; seed=; net=; checkpoint=; output=
- CShaper: config=baseline_configs/cshaper_eval.yaml; seed=; net=; checkpoint=ckpts/CShaper_DMFNet_128_ephochs_100.pth; output=
- Cellpose3D: config=baseline_configs/cellpose3d_finetune.yaml; seed=; net=; checkpoint=; output=

## Output Paths

- revision_status.md
- benchmark_manifest.csv
- results_long.csv
- rna_i_annotation_queue.csv
- ood_dataset_compatibility.csv
- leakage_audit.csv
- revision_command_log.md
- baseline_configs/
- figures_revision_draft/
- failure_cases/

## Git Status After Generation

```text
M 1_train_segmentation.py
 M 2_5_validate_segmentation.py
 M 3_run_segmentation.py
 M 3_test_segmentation.py
 M 4_semi_train_segmentation.py
 M 4_train_topologically.py
 M 5_validate_semi_supervised_topologically.py
 M README.md
 M README_zh.md
 M data_utils/datasets.py
 M data_utils/transforms.py
 M networks/DMFNet16.py
 M networks/__init__.py
 M para_config/3_TUNETr_running_sTUNETr.yaml
 M preprocess_script.py
 M run_commands.txt
 M segmentation_utils/ProcessLib.py
 M segmentation_utils/instance_segmentation.py
 M segmentation_utils/prediction.py
?? CellAtlas_end_to_end_pipeline.ipynb
?? baseline_configs/
?? batch_run_segmentation.py
?? benchmark_manifest.csv
?? cellatlas_workflow/
?? convert_mouse_tiff_to_rundataset.py
?? docs/
?? downsample_sr_embryos_z.py
?? failure_cases/
?? figures_revision_draft/
?? generic_quantification.py
?? leakage_audit.csv
?? merge_running_sr_x4_intensity.py
?? networks/ukan3d.py
?? ood_dataset_compatibility.csv
?? para_config/1_EDTDMFNet_TRAIN.yaml
?? para_config/1_UKAN3D_TRAIN.yaml
?? para_config/3_EDTDMFNet_running.yaml
?? para_config/3_TUNETr_running_arabidopsis.yaml
?? para_config/3_TUNETr_running_cross_species.yaml
?? para_config/3_TUNETr_running_mouse_mTmG.yaml
?? para_config/3_TUNETr_running_new6.yaml
?? para_config/3_TUNETr_running_sTUNETr_SREmbryos.yaml
?? para_config/3_UKAN3D_running.yaml
?? para_config/generated_notebook/
?? results_long.csv
?? revision_command_log.md
?? revision_scripts/
?? revision_status.md
?? rna_i_annotation_queue.csv
?? run_segmentation_notebook.ipynb
?? run_watershed_mouse.py
?? setup_sr_embryos.py
?? test_config_iTUNETr.yaml
?? test_corrupted_file.py
?? test_output_170704/
```

## New6 Mixed DMFNet/TUNETr Rerun

- started_local: 2026-06-22T13:19:04+08:00
- repo_root: /home/zelinli6/CellAtlas
- branch: revision/ctransformer-20260620
- commit: 6f72507ecb0ffb8aa76cd03504fa516e4c77580e
- python_executable: /home/zelinli6/miniconda3/envs/CellUNetr/bin/python
- output_data_path: OutputData/RunningDataset_new6_DMFNet_pre100_TUNETr_post100
- embryos: 260504pie1plc1p1, 260504pie1plc1p2, 260504pie1plc1p3, 260520plc1lin12p1, 260520plc1lin12p2, 260520plc1lin12p3
- rule: timepoints 001-099 use DMFNet; timepoints >=100 use sTUNETr/TUNETr
- checkpoint_policy: existing checkpoints read-only; no checkpoint files overwritten
- raw_data_policy: raw data read-only; generated segmentation written to new output directory

### Commands

```bash
CUDA_VISIBLE_DEVICES=1 /home/zelinli6/miniconda3/envs/CellUNetr/bin/python 3_run_segmentation.py -cfg para_config/3_DMFNet_running_new6_pre100.yaml -gpu 0 > logs/new6_mixed_dmfnet_pre100.log 2>&1
CUDA_VISIBLE_DEVICES=2 /home/zelinli6/miniconda3/envs/CellUNetr/bin/python 3_run_segmentation.py -cfg para_config/3_TUNETr_running_new6_post100.yaml -gpu 0 > logs/new6_mixed_tunetr_post100.log 2>&1
/home/zelinli6/miniconda3/envs/CellUNetr/bin/python 3_run_segmentation.py -cfg para_config/3_new6_mixed_membrane2cell.yaml -gpu 0 > logs/new6_mixed_membrane2cell.log 2>&1
```

### Configs And Checkpoints

- DMFNet_pre100: config=para_config/3_DMFNet_running_new6_pre100.yaml; seed=1024; net=DMFNet; checkpoint=ckpts/DMFNet_1_20230904/model_epoch_5000_best.pth; timepoint_min=1; timepoint_max=99; output=OutputData/RunningDataset_new6_DMFNet_pre100_TUNETr_post100
- TUNETr_post100: config=para_config/3_TUNETr_running_new6_post100.yaml; seed=1024; net=SwinUNETR; checkpoint=ckpts/sTUNETr_1_20240203/model_epoch_960_edt9_sTUNETr.pth; timepoint_min=100; timepoint_max=null; output=OutputData/RunningDataset_new6_DMFNet_pre100_TUNETr_post100
- mixed_membrane2cell: config=para_config/3_new6_mixed_membrane2cell.yaml; seed=1024; net=n/a; checkpoint=n/a; output=OutputData/RunningDataset_new6_DMFNet_pre100_TUNETr_post100

### Package Versions

- python: 3.9.16
- torch: 1.10.1+cu111
- monai: 1.2.0
- numpy: 1.21.0
- nibabel: 5.0.1
- scipy: 1.10.0
- scikit-image: 0.16.2
- PyYAML: 6.0

### Final Output Counts

- completed_local: 2026-06-22T15:15:04+08:00
- SegMemb completeness: PASS
- SegCell completeness: PASS
- total SegMemb files: 1353
- total SegCell files: 1353
- 260504pie1plc1p1: raw=230; SegMemb=230; SegCell=230; DMFNet_pre100=99; TUNETr_post100=131
- 260504pie1plc1p2: raw=230; SegMemb=230; SegCell=230; DMFNet_pre100=99; TUNETr_post100=131
- 260504pie1plc1p3: raw=230; SegMemb=230; SegCell=230; DMFNet_pre100=99; TUNETr_post100=131
- 260520plc1lin12p1: raw=221; SegMemb=221; SegCell=221; DMFNet_pre100=99; TUNETr_post100=122
- 260520plc1lin12p2: raw=221; SegMemb=221; SegCell=221; DMFNet_pre100=99; TUNETr_post100=122
- 260520plc1lin12p3: raw=221; SegMemb=221; SegCell=221; DMFNet_pre100=99; TUNETr_post100=122
- logs: logs/new6_mixed_dmfnet_pre100.log, logs/new6_mixed_tunetr_post100.log, logs/new6_mixed_membrane2cell.log

## New6 DMFNet Tp100-150 Trial

- started_local: 2026-06-22T16:06:35+08:00
- completed_local: 2026-06-22T16:44:10+08:00
- repo_root: /home/zelinli6/CellAtlas
- branch: revision/ctransformer-20260620
- python_executable: /home/zelinli6/miniconda3/envs/CellUNetr/bin/python
- output_data_path: OutputData/RunningDataset_new6_DMFNet_tp100_150
- embryos: 260504pie1plc1p1, 260504pie1plc1p2, 260504pie1plc1p3, 260520plc1lin12p1, 260520plc1lin12p2, 260520plc1lin12p3
- rule: timepoints 100-150 use DMFNet for this comparison trial
- checkpoint_policy: existing checkpoints read-only; no checkpoint files overwritten
- raw_data_policy: raw data read-only; generated segmentation written to new output directory

### Commands

```bash
CUDA_VISIBLE_DEVICES=1 /home/zelinli6/miniconda3/envs/CellUNetr/bin/python 3_run_segmentation.py -cfg para_config/3_DMFNet_running_new6_tp100_150.yaml -gpu 0 > logs/new6_dmfnet_tp100_150.log 2>&1
/home/zelinli6/miniconda3/envs/CellUNetr/bin/python 3_run_segmentation.py -cfg para_config/3_DMFNet_new6_tp100_150_membrane2cell.yaml -gpu 0 > logs/new6_dmfnet_tp100_150_membrane2cell.log 2>&1
```

### Configs And Checkpoints

- DMFNet_tp100_150: config=para_config/3_DMFNet_running_new6_tp100_150.yaml; seed=1024; net=DMFNet; checkpoint=ckpts/DMFNet_1_20230904/model_epoch_5000_best.pth; timepoint_min=100; timepoint_max=150; output=OutputData/RunningDataset_new6_DMFNet_tp100_150
- DMFNet_tp100_150_membrane2cell: config=para_config/3_DMFNet_new6_tp100_150_membrane2cell.yaml; seed=1024; net=n/a; checkpoint=n/a; output=OutputData/RunningDataset_new6_DMFNet_tp100_150

### Output Counts

- SegMemb completeness: PASS
- SegCell completeness: PASS
- total SegMemb files: 306
- total SegCell files: 306
- per embryo: each of the six embryos has SegMemb=51 and SegCell=51 for timepoints 100-150, with 0 missing, 0 extra and 0 duplicate timepoints.
- logs: logs/new6_dmfnet_tp100_150.log, logs/new6_dmfnet_tp100_150_membrane2cell.log
