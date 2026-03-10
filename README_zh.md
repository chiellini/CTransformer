# CTransformer

[English](./README.md) | [简体中文](./README_zh.md)

Deep-transformer-based 3D cell membrane tracking with subcellular-resolved molecular quantification.

本仓库实现 CTransformer 的核心代码，重点覆盖：
- TUNETr: 3D/4D 细胞膜分割与拓扑约束训练
- MolQuantifier: 细胞形态与接触界面的定量分析
- GUI 数据生成: 面向 ITK-SNAP-CVE 的可视化数据组织

m2nGAN（膜到伪核生成）在独立仓库维护：<https://github.com/chiellini/m2nGAN>

相关项目与手册风格参考 CMap：<https://github.com/chiellini/CMap>

## 目录
- [1. 项目总览](#1-项目总览)
- [2. 目录总结（全仓库）](#2-目录总结全仓库)
- [3. 脚本分工（1 到 8）](#3-脚本分工1-到-8)
- [4. 快速开始](#4-快速开始)
- [5. 数据组织约定](#5-数据组织约定)
- [6. 模块映射](#6-模块映射)
- [7. 常见注意事项](#7-常见注意事项)
- [8. 相关链接](#8-相关链接)
- [9. License](#9-license)

---

## 1. 项目总览

### 1.1 一句话说明
CTransformer 从膜通道出发，构建胚胎 4D 细胞形态图谱，支持后续谱系追踪与分子表达定量。

### 1.2 主流程图（README 内嵌）

```mermaid
flowchart LR
    A[RawMemb 4D stacks] --> B[TUNETr / iTUNETr / sTUNETr / 4dTUNETr]
    B --> C[SegMemb]
    C --> D[SegCell instance]
    D --> E[Cell identity reassignment]
    E --> F[Morphology + Contact Quantification]
    F --> G[GUI-ready data for ITK-SNAP-CVE]
    D -. optional .-> H[m2nGAN repo]
    H -. pseudo nuclei .-> I[Lineage tracing tools]
```

### 1.3 核心能力
- 多网络支持：`UNet`、`VNet`、`DMFNet`、`UNETR`、`SwinUNETR`、`ParallelSwinUNETR`
- 训练形态：监督训练、4D 训练、拓扑约束训练、半监督训练
- 评估维度：膜分割误差 + 细胞实例分割指标（Dice/Jaccard/HD 等）
- 下游分析：体积、表面积、细胞-细胞接触面积、形态统计聚合

---

## 2. 目录总结（全仓库）

```text
CTransformer/
├─ 1_*.py ~ 8_*.py               # 主流水线脚本（训练/验证/推理/后处理/量化/GUI）
├─ run_segmentation.py           # 旧版一体化推理脚本
├─ preprocess_script.py          # 数据预处理辅助脚本
├─ calculate_quantitively.py     # 定量分析相关脚本
├─ put_apoptotic_cells.py        # 凋亡细胞相关处理
├─ data_utils/                   # 数据集定义、增强、采样、变换
├─ networks/                     # 分割网络实现（UNet/VNet/DMFNet/UNETR/SwinUNETR）
├─ segmentation_utils/           # 推理与实例分割后处理
├─ train_utils/                  # 损失函数、训练可视化、验证、拓扑函数
├─ lineage_gui_utils/            # 谱系树和 GUI 数据生成工具
├─ utils/                        # IO、形态工具、Nifti 数据集工具
├─ para_config/                  # YAML 配置中心（训练/验证/推理）
├─ tem_important_files/          # 中间字典等临时/重要文件
├─ *.ipynb                       # 拓扑损失与实验探索 notebook
├─ environment.yml               # 环境依赖（CUDA + PyTorch + 生物图像处理栈）
└─ SBATCH_submit_script.sh       # 集群提交脚本样例
```

---

## 3. 脚本分工（1 到 8）

| 阶段 | 脚本 | 作用 |
|---|---|---|
| 1 | `1_train_segmentation.py` | 3D 监督训练 |
| 1-4D | `1_4D_train_segmentation.py` | 4D 上下文训练 |
| 2.5 | `2_5_validate_segmentation.py` | 训练中验证（膜 + 细胞） |
| 3 | `3_test_segmentation.py` | 测试集推理 |
| 3 | `3_run_segmentation.py` | 运行集推理并可选实例分割 |
| 4 | `4_train_topologically.py` | 拓扑约束训练 |
| 4 | `4_train_enhancement.py` | 增强版拓扑训练 |
| 4 | `4_train_enhancement_trying_mp.py` | 多进程增强训练尝试 |
| 4 | `4_semi_train_segmentation.py` | 半监督训练 |
| 5 | `5_validate_semi_supervised_topologically.py` | 半监督/拓扑验证与阈值扫描 |
| 6 | `6_build_cell_shape_map.py` | 细胞身份重映射（SegCell 对齐生物学命名） |
| 7 | `7_cell_morphological_analysis.py` | 体积/表面积/接触面积统计 |
| 8 | `8_generate_gui_data.py` | 生成 GUI（cell-wise / fate-wise）数据 |

说明：
- `6/7/8` 含 `for_app` 版本，面向 `CellAppData` 目录布局。
- `run_segmentation.py` 是旧路径，保留可参考，不是唯一入口。

---

## 4. 快速开始

### 4.1 环境

```bash
conda env create -f environment.yml
conda activate CellUNetr
```

推荐：
- Linux + CUDA GPU（脚本中默认 GPU 流程）
- Python 3.9（见 `environment.yml`）

### 4.2 配置
所有主脚本通过 `-cfg/--cfg` 读取 YAML（由 `para_config/parser.py` 解析并合并）。

常见配置文件命名模式：
- `1_*_TRAIN.yaml`：训练
- `2_*_VALIDATE.yaml`：验证
- `3_*_running*.yaml`：推理
- `4_*` / `5_*`：拓扑与半监督训练/验证

### 4.3 一套最小流程（示例）

```bash
# 1) 训练（示例：3DUNet）
python 1_train_segmentation.py -cfg para_config/1_3DUNet_TRAIN.yaml -gpu 0

# 2) 验证（示例：3DUNet）
python 2_5_validate_segmentation.py -cfg para_config/2_3DUNet_VALIDATE.yaml -gpu 0

# 3) 推理（示例：TUNETr 运行配置）
python 3_run_segmentation.py -cfg para_config/3_TUNETr_running_iTUNETr.yaml -gpu 0
```

拓扑训练示例：

```bash
python 4_train_topologically.py -cfg para_config/1_1_TUNETr_Topologically_TRAIN.yaml --logging_suffix topo -gpu 0
```

---

## 5. 数据组织约定

不同脚本对目录命名有约束，核心模式如下：

```text
<root>/
└─ <embryo_name>/
   ├─ RawMemb/
   │  └─ <embryo>_<tp>_rawMemb.nii.gz
   ├─ RawNuc/                       # 仅部分流程需要
   │  └─ <embryo>_<tp>_rawNuc.nii.gz
   ├─ SegMemb/                      # 推理输出
   ├─ SegCell/                      # 实例分割输出
   └─ ...                           # CD 文件、统计文件等
```

输出常见位置：
- `./ckpts/<net>/`：权重与配置快照
- `./OutputData/.../SegMemb`：膜分割结果
- 细胞图谱与统计：由 `6/7/8` 脚本按参数路径写入

---

## 6. 模块映射

### 6.1 TUNETr（本仓库）
- 训练入口：`1_*`, `4_*`
- 验证入口：`2_5_*`, `5_*`
- 推理入口：`3_*`

### 6.2 m2nGAN（外部仓库）
- 地址：<https://github.com/chiellini/m2nGAN>
- 输入：本仓库生成的细胞形态/分割结果
- 输出：伪核图像，用于后续谱系追踪

### 6.3 MolQuantifier（本仓库）
- 入口：`6_*`、`7_*`、`8_*`
- 产出：细胞级和接触级统计 + GUI 可视化数据

---

## 7. 常见注意事项

- `-gpu` 参数在部分脚本中默认是列表风格，实际使用建议传单卡 `-gpu 0` 或按脚本现有格式传入。
- `6/7/8` 脚本内有若干硬编码路径示例，使用前需要改成你本地数据路径。
- 配置中网络名需与 `networks/__init__.py` 暴露名一致，否则会在 `getattr(networks, net)` 处报错。
- NIfTI 命名后缀和时间点命名（如 `001`）必须统一，否则数据集类会读不到文件。

---

## 8. 相关链接

- CTransformer 数据与软件（Figshare DOI）  
  <https://doi.org/10.6084/m9.figshare.27085657>

- m2nGAN 仓库  
  <https://github.com/chiellini/m2nGAN>

- CMap 仓库（手册排版参考）  
  <https://github.com/chiellini/CMap>

---

## 9. License

MIT License. See `LICENSE`.