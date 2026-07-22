# CTransformer

[English](./README.md) | [简体中文](./README_zh.md)

基于深度 transformer 的 3D 细胞膜追踪与亚细胞分辨率分子定量框架。

如果你是为了返修文章、重新跑结果而回到这个仓库，请优先阅读第 3–5 节和 `run_commands.txt`。

本仓库实现 CTransformer 的核心流程，重点覆盖：
- TUNETr：3D/4D 细胞膜分割与拓扑约束训练
- MolQuantifier：细胞形态与接触界面的定量分析
- GUI 数据生成：面向 ITK-SNAP-CVE 的可视化数据组织
- 膜到伪核模块 `m2nGAN`，现已合入本仓库的 `m2ngan/` 目录统一维护

相关手册与排版风格参考 CMap：<https://github.com/chiellini/CMap>

## 目录
- [1. 项目总览](#1-项目总览)
- [2. 脚本分工](#2-脚本分工)
- [3. 新机器环境准备](#3-新机器环境准备)
- [4. 数据、权重与必需文件](#4-数据权重与必需文件)
- [5. 标准返修/复现流程](#5-标准返修复现流程)
- [6. 可选训练、验证与测试推理](#6-可选训练验证与测试推理)
- [7. 命令手册](#7-命令手册)
- [8. 常见问题](#8-常见问题)
- [9. 相关链接](#9-相关链接)
- [10. License](#10-license)

---

## 1. 项目总览

### 1.1 一句话说明
CTransformer 从膜通道出发，构建胚胎 4D 细胞形态图谱，并支持后续谱系追踪与分子表达定量。

### 1.2 主流程图

```mermaid
flowchart LR
    A[RawMemb 4D stacks] --> B[TUNETr / iTUNETr / sTUNETr / 4dTUNETr]
    B --> C[SegMemb]
    C --> D[SegCell instance]
    D --> E[Cell identity reassignment]
    E --> F[Morphology + contact quantification]
    F --> G[GUI-ready data for ITK-SNAP-CVE]
    D -. optional .-> H[集成的 m2nGAN]
    H -. pseudo nuclei .-> I[Lineage tracing tools]
```

### 1.3 核心能力
- `networks/__init__.py` 中导出了多个网络；常见名称包括 `UNet`、`VNet`、`DMFNet`、`UNETR`、`SwinUNETR`、`ParallelSwinUNETR`、`OriginalSwinUNETR`、`ViT`、`MDFNetBin`、`TopoConstraintDMFNet` 和 `TopoDMFNet`
- 训练模式：监督训练、4D 训练、拓扑约束训练、半监督训练
- 评估维度：膜分割指标 + 细胞实例分割指标（Dice、Jaccard、HD95 等）
- 下游分析：体积、表面积、细胞-细胞接触面积、形态统计汇总
- GUI 导出：cell-wise 与 fate-wise 数据

### 1.4 关键文件位置
- `1_*.py ~ 8_*.py`：主流程入口
- `para_config/`：训练、验证、推理和后处理 YAML
- `data_utils/`：数据集定义、变换与采样
- `segmentation_utils/`：预测与膜到细胞后处理
- `train_utils/`：损失函数、验证和拓扑工具
- `lineage_gui_utils/`：谱系树与 GUI 数据生成
- `m2ngan/`：已集成的膜到伪核模型、工作流与 AceTree 工具
- `run_commands.txt`：更完整的命令手册，包含变体与 shell 说明
- `preprocess_script.py`、`calculate_quantitively.py`、`put_apoptotic_cells.py`：辅助工具和旧流程脚本

---

## 2. 脚本分工

| 阶段 | 脚本 | 作用 | 典型输入 / 输出 |
|---|---|---|---|
| 1 | `1_train_segmentation.py` | 3D 监督训练 | 训练数据 → `./ckpts/<net>/` |
| 1-4D | `1_4D_train_segmentation.py` | 4D 上下文训练 | 4D 数据 → `./ckpts/<net>/` |
| 2.5 | `2_5_validate_segmentation.py` | 训练期验证 | 验证数据 + checkpoint 目录 → 指标与 `./OutputData/...` |
| 3 | `3_test_segmentation.py` | 测试集推理 | test 布局 → `./OutputData/<net>_testing` |
| 3 | `3_run_segmentation.py` | 运行集推理 + 可选细胞实例分割 | running 数据集 → `output_data_path` 下的 `SegMemb` / `SegCell` |
| 4 | `4_train_topologically.py` | 拓扑约束训练 | 训练数据 + topology loss → `./ckpts/<net>/` |
| 4 | `4_train_enhancement.py` | 增强版拓扑训练 | 训练数据 + enhancement 路径 → `./ckpts/<net>/` |
| 4 | `4_train_enhancement_trying_mp.py` | 多进程变体 | 实验性训练路径 |
| 4 | `4_semi_train_segmentation.py` | 半监督训练 | pseudo / synthesized 数据 → `./ckpts/<net>/` |
| 5 | `5_validate_semi_supervised_topologically.py` | 半监督 / 拓扑验证 | checkpoint + 验证数据 → 阈值扫描结果 |
| 6 | `6_build_cell_shape_map.py` | 细胞身份重映射 | `SegCell` + 标注 → 细胞图谱输出 |
| 7 | `7_cell_morphological_analysis.py` | 形态与接触统计 | identity-assigned cells → `Statistics/` |
| 8 | `8_generate_gui_data.py` | GUI 数据生成 | 原始数据 + cell map + fate 表 → GUI 目录 |

说明：
- `6/7/8` 也有 `for_app` 版本，面向 `CellAppData` 布局。
- `run_segmentation.py` 保留用于兼容与参考。
- 如果脚本在 `getattr(networks, net)` 或 `getattr(datasets, dataset_name)` 处报错，请检查 `networks/__init__.py` 与 `data_utils/datasets.py` 中的名称是否一致。

---

## 3. 新机器环境准备

### 3.1 环境

```bash
conda env create -f environment.yml
conda activate CellUNetr
```

推荐：
- Linux + CUDA GPU
- Python 3.9（环境文件就是按这个版本附近固定的）

重要说明：
- `environment.yml` 里仍包含原始导出时的机器专属 `prefix` 行。它应当被当作模板使用，而不是你本地机器的固定路径；如果 `conda env create` 报错，可以在本地副本里删除或忽略该 `prefix`。
- 这个项目依赖 PyTorch、MONAI，以及若干 topology / bioimage 相关包，这些都已经列在 `environment.yml` 中。

### 3.2 运行前先检查
如果你是为了文章返修/复现，请先把 YAML 中的本地路径改好：
- `trained_model` 或 `validating_restore_model`
- `validating_restore_path`（当某个 config 需要扫描 checkpoint 目录时）
- `run_data_path`
- `output_data_path`
- `running_embryo_names`
- `train_data_dir` / `valid_data_dir`（如果要重新训练或验证）
- 脚本 `6/7/8` 所需的 `name_dictionary_path`、`cell_fate_dictionary`、annotation 根目录

---

## 4. 数据、权重与必需文件

### 4.1 数据包
官方数据包链接：

- Figshare DOI：<https://doi.org/10.6084/m9.figshare.27085657>

仓库本身不存放大体积数据包或 checkpoint。你需要把文件放到 config 所引用的路径下，或者直接修改 config 适配你的本地目录结构。

### 4.2 训练 / 验证目录结构
标准训练与验证 loader 期望如下结构：

```text
DataSource/
└─ TrainingandEvaluation/
   ├─ training/
   │  ├─ RawMemb/
   │  ├─ RawNuc/
   │  └─ SegMemb/
   └─ evaluation/
      ├─ RawMemb/
      ├─ RawNuc/
      ├─ SegMemb/
      ├─ SegNuc/
      └─ SegCell/
```

说明：
- `NiigzTrainDataset` 会读取 training 根目录。
- `NiigzValidateDataset` 会读取 evaluation 根目录；如果启用了细胞实例指标，还需要对应的 `SegCell` 作为 ground truth。
- 默认 config 使用核通道输入，因此标准 3D 训练/验证流程下 `RawNuc` 是必须存在的。

### 4.3 运行 / 返修目录结构
标准运行路径使用按胚胎划分的输入根目录和独立输出根目录：

```text
DataSource/
└─ RunningDataset/
   └─ <embryo>/
      ├─ RawMemb/
      │  └─ <embryo>_<tp>_rawMemb.nii.gz
      └─ RawNuc/
         └─ <embryo>_<tp>_rawNuc.nii.gz
```

输出会写到 `output_data_path` 指定的位置：

```text
<output_data_path>/
└─ <embryo>/
   ├─ SegMemb/
   │  └─ <embryo>_<tp>_segMemb.nii.gz
   └─ SegCell/
      └─ <embryo>_<tp>_segCell.nii.gz
```

重要：
- 对于当前标准 3D running loader，请同时准备 `RawMemb` 和 `RawNuc`。数据集类在标准运行路径下会同时读取这两个通道。
- 一些更高级的 4D / SR 配置会使用不同的数据集类和不同的本地根目录；如果需要这些变体，请看 `run_commands.txt`。

### 4.4 checkpoint / restore 对照表

| 配置 | 用途 | 期望的本地 checkpoint / restore |
|---|---|---|
| `para_config/3_TUNETr_running_iTUNETr.yaml` | 文章返修主路径：膜预测 + 细胞分割 | `./ckpts/iTUNETr_1_20231128/model_topoloss_6000_best_iTUNETr.pth` |
| `para_config/3_TUNETr_running_sTUNETr.yaml` | 基于已有 `SegMemb` 的细胞分割重跑 | `./ckpts/sTUNETr_1_20240203/model_epoch_1000_edt6_sTUNETr.pth` |
| `para_config/3_TUNETr_running_4dTUNETr.yaml` | 高级 4D / SR 变体 | 需要在 YAML 中设置本地 `trained_model` 路径 |
| `para_config/3_TUNETr_test.yaml` | 留出测试集推理 | `./ckpts/TUNETr_20231009/model_epoch_5150_topoloss_best.pth` |
| `para_config/2_TUNETr_VALIDATE.yaml` | 扫描 checkpoint 目录做验证 | `./ckpts/sTUNETr_1_20240203/` |
| `para_config/5_Semi_Supervised_Topologically_Validate.yaml` | 半监督 / 拓扑验证 | `./ckpts/SwinUNETR_1_20230904/model_epoch_5000_best.pth` |

如果你是从头训练，训练脚本会把 checkpoint 写到 `./ckpts/<net>/`，并保存 `model_epoch_*.pth` 与 `model_last.pth`。

### 4.5 下游步骤需要的谱系 / 标注文件
后处理脚本会需要这些类型的文件：
- `name_dictionary_TUNETr.csv` 或兼容的 `name_dictionary.csv`
- `CellFate.xls`
- `CD<embryo>.csv`
- `AnnotatedNuc/<embryo>_<tp>_annotatedNuc.nii.gz`
- 对于 app 格式工作流，还需要 `_for_app` 脚本对应的 `CellAppData` 目录结构

---

## 5. 标准返修/复现流程

### 5.1 按回车前先确认
标准文章返修路径建议先检查下面这些项：

- [ ] `conda activate CellUNetr` 在你的机器上可用
- [ ] 选中的 running YAML 已经指向本地的 `trained_model`、`run_data_path` 和 `output_data_path`
- [ ] `running_embryo_names` 与你想处理的胚胎列表一致
- [ ] `run_data_path` 下每个胚胎都存在 `RawMemb` 和 `RawNuc`
- [ ] `trained_model` 指向的 checkpoint 文件真实存在
- [ ] `is_predict_memb` 与 `is_segment_cell` 的设置符合你的目标
- [ ] `is_input_nuc_channel` 与你准备的数据一致
- [ ] `output_data_path` 目录可写

### 5.2 主返修命令
文章返修最常见的路径是用这个 running config：它先预测膜，再生成细胞实例。

```bash
python 3_run_segmentation.py -cfg para_config/3_TUNETr_running_iTUNETr.yaml -gpu 0
```

它会：
- 加载 `trained_model` 中的 checkpoint
- 读取 `run_data_path/<embryo>/RawMemb` 和 `RawNuc`
- 把膜分割结果写到 `<output_data_path>/<embryo>/SegMemb`
- 如果 `is_segment_cell: True`，会继续把膜结果转成细胞实例并写到 `<output_data_path>/<embryo>/SegCell`

说明：
- 如果某个 running config 把 `is_predict_memb` 设成 `False`，它就默认 `output_data_path` 下已经有 `SegMemb`，只做细胞实例后处理。
- 如果你要跑 4D / SR config，请先确认 YAML 是否适合你当前机器。

### 5.3 后续身份映射与定量分析
当 `SegCell` 准备好之后，再用显式路径跑后续步骤：

```bash
python 6_build_cell_shape_map.py \
  --embryo_names 170704plc1p1,200113plc1p2 \
  --segmented_root_path <ABS_PATH_TO_OUTPUT_DATA_ROOT> \
  --annotated_root_path <ABS_PATH_TO_ANNOTATED_ROOT> \
  --name_dictionary_path <ABS_PATH_TO_name_dictionary_TUNETr.csv> \
  --cell_fate_dictionary <ABS_PATH_TO_CellFate.xls> \
  --output_saving_path <ABS_PATH_TO_CELLULAR_MAP_OUTPUT>
```

```bash
python 7_cell_morphological_analysis.py \
  --embryo_names 170704plc1p1 \
  --cell_identity_assigned_path <ABS_PATH_TO_CELLULAR_MAP_OUTPUT> \
  --annotated_root_path <ABS_PATH_TO_ANNOTATED_ROOT> \
  --name_dictionary_path <ABS_PATH_TO_name_dictionary_TUNETr.csv>
```

```bash
python 8_generate_gui_data.py \
  --is_generate_cell_wise_gui_data true \
  --is_generate_fate_wise_gui_data true \
  --embryo_names 200113plc1p2 \
  --cell_identity_assigned_path <ABS_PATH_TO_CELLULAR_MAP_OUTPUT> \
  --raw_3d_data_root <ABS_PATH_TO_RAW_DATA_ROOT> \
  --name_dictionary_path <ABS_PATH_TO_name_dictionary_TUNETr.csv> \
  --save_cell_wise_gui_folder <ABS_PATH_TO_SAVE_CELL_WISE_GUI> \
  --cell_fate_dictionary <ABS_PATH_TO_CellFate.xls> \
  --to_save_fate_wise_gui_folder <ABS_PATH_TO_SAVE_FATE_WISE_GUI>
```

预期输出：
- cell map 文件写到 `<ABS_PATH_TO_CELLULAR_MAP_OUTPUT>/<embryo>/`
- 中间 CSV 写到 `<ABS_PATH_TO_CELLULAR_MAP_OUTPUT>/middle_materials/<embryo>/`
- 统计结果写到 `<ABS_PATH_TO_CELLULAR_MAP_OUTPUT>/Statistics/<embryo>/`
- GUI 数据写到 script 8 传入的目录

如果你使用的是 `CellAppData` 布局，请改用 `run_commands.txt` 里列出的 `_for_app` 版本。

---

## 6. 可选训练、验证与测试推理

如果你需要重新训练或者对比模型，就看这一节。文章返修通常不需要从头训练。

### 6.1 训练示例

```bash
python 1_train_segmentation.py \
  -cfg para_config/1_3DUNet_TRAIN.yaml \
  -gpu 0 \
  --logging_suffix train_3dunet
```

```bash
python 4_train_topologically.py \
  -cfg para_config/1_1_TUNETr_Topologically_TRAIN.yaml \
  -gpu 0 \
  --logging_suffix topo_train
```

```bash
python 4_semi_train_segmentation.py \
  -cfg para_config/4_TUNETr_Semisupervised_TRAIN_sTUNETr.yaml \
  -gpu 0 \
  --logging_suffix semi_train
```

### 6.2 验证示例

```bash
python 2_5_validate_segmentation.py \
  -cfg para_config/2_TUNETr_VALIDATE.yaml \
  -gpu 0 \
  --logging_suffix validate_tunetr
```

```bash
python 5_validate_semi_supervised_topologically.py \
  -cfg para_config/5_Semi_Supervised_Topologically_Validate.yaml \
  -gpu 0 \
  --logging_suffix topo_validate
```

### 6.3 留出集 / 测试集推理

```bash
python 3_test_segmentation.py \
  -cfg para_config/3_TUNETr_test.yaml \
  -gpu 0
```

这个路径会使用 YAML 中的 `test_data_path`，并写到 `./OutputData/<net>_testing`。

---

## 7. 命令手册

`run_commands.txt` 里放的是更完整的命令手册：4D / SR 变体、app 格式后处理、Linux shell 换行方式，以及可选的 `compileall` 快速检查。

你可以把它当作命令变体参考，但把这份 README 当成新机器复现的主入口。

原独立 m2nGAN 仓库已经合入。只有膜通道时，可以直接生成完整的 CellAtlas running 数据集：

```bash
python -m cellatlas_workflow.cli run-m2ngan rawmemb \
  --input-root <原始数据根目录> \
  --output-root <标准数据集根目录> \
  --device cuda:2
```

从 `SegCell` 生成伪核时，查看 `run-m2ngan segcell --help`。

---

## 8. 常见问题

- `environment.yml` 是从原机器导出的环境文件，里面仍有机器专属的 `prefix` 行。
- 很多旧 YAML 仍然指向 `/home/cimda/...` 或其他本地路径；返修前要改掉。
- 标准 running loader 需要 `RawMemb` 和 `RawNuc` 同时存在。
- `dataset_name` 必须与 `data_utils/datasets.py` 里的类名一致。
- `net` 必须与 `networks/__init__.py` 暴露的名字一致。
- `-gpu` 通常写成 `-gpu 0`，但解析器也支持 `-gpu 0,1` 和 `-gpu [0,1]`。
- `6/7/8` 脚本都带有硬编码默认路径；真正跑的时候一定要显式传路径参数。
- `CellAppData` 工作流和标准 `DataSource` 布局是两套东西。
- 如果 `SegCell` 或 `Statistics` 是空的，先检查 `trained_model`、`output_data_path`、`running_embryo_names` 和 `is_segment_cell`。

---

## 9. 相关链接

- CTransformer 数据与软件包（Figshare DOI）<br>
  <https://doi.org/10.6084/m9.figshare.27085657>

- 集成版 m2nGAN 文档：`m2ngan/README.md`
- 原 m2nGAN 上游仓库：<https://github.com/chiellini/m2nGAN>

- CMap 仓库（手册布局参考）<br>
  <https://github.com/chiellini/CMap>

---

## 10. License

MIT License. See `LICENSE`.
