# CellAtlas

This repository implements a 4D (3D+time) cell-segmentation and analysis pipeline for living *C. elegans* embryos.  
It combines modern 3D convolutional networks with topological priors and lineage information to obtain accurate membrane and cell segmentations up to the late pre-hatching stages.

The code is organized as a sequence of numbered scripts in the project root (`1_xx.py`–`8_xx.py`) together with reusable components under `networks/`, `data_utils/`, `segmentation_utils/`, `train_utils/`, and `lineage_gui_utils/`.  
This README is written to help reviewers understand how the pieces fit together, what each numbered script does, and how the implementation relates to the methodology described in the accompanying manuscript.

---

## High-level overview

- **Imaging data**: 3D confocal time-lapse stacks of *C. elegans* embryos with membrane and (optionally) nuclear channels, stored as NIfTI volumes.
- **Goal**: For each embryo and each time point, obtain an accurate instance segmentation of all cells, associate them with biological cell names (lineage), and extract morphological and contact statistics.
- **Approach**:
  - Train 3D/4D deep networks for membrane segmentation (`1_xx.py`, `4_xx.py`).
  - Use membrane predictions to derive cell-instance segmentations and select the best models (`2_5_validate_segmentation.py`, `3_xx.py`, `5_xx.py`).
  - Incorporate **topological losses** (via persistent homology and Wasserstein distances) and **semi-supervision** to regularize training (`4_xx.py`).
  - Build lineage-consistent cell identity maps and compute cell-level morphological descriptors (`6_xx.py`, `7_xx.py`).
  - Package the results into GUI-friendly formats for visual inspection and cell-/fate-wise exploration (`8_xx.py`).

The main networks are defined under `networks/` (e.g. UNet, VNet, DMFNet, Swin-UNETR/TUNETr-style models), data loading and augmentation under `data_utils/`, loss functions and topological utilities under `train_utils/`, and post-processing under `segmentation_utils/`.

---

## Numbered scripts: end-to-end workflow

The top-level scripts are numbered to reflect an approximate chronological workflow from model training to biological analysis.  
All scripts use a common YAML-based configuration system implemented in `para_config/parser.py`.

### 1. Supervised training – baseline 3D and 4D models

- **`1_train_segmentation.py`**  
  - Trains a supervised 3D membrane-segmentation network on labelled volumes.  
  - Uses the configuration specified by `-cfg/--cfg` (e.g. `TRAIN`), which defines the dataset (`data_utils/datasets.py`), network architecture (`networks`), optimizer, and loss in `train_utils/criterions`.  
  - Supports single- and multi-GPU training and optional visualization via `train_utils/show_train.Visualizer`.

- **`1_4D_train_segmentation.py`**  
  - Similar to `1_train_segmentation.py`, but designed for 4D inputs where temporal context (adjacent time points) is used during training.  
  - Uses a cycling sampler (`data_utils/sampler.CycleSampler`) to iterate over the 4D training dataset and periodically saves model checkpoints for later selection.

### 2. Model selection and validation

- **`2_5_validate_segmentation.py`**  
  - Performs model selection and validation over a directory of trained checkpoints.  
  - For each checkpoint, it:
    - Reconstructs the network and loads the weights.
    - Evaluates membrane segmentation via `train_utils.validation_during_training.validate_memb_seg_assembly`, reporting per-embryo and global losses (e.g. MSE, negative log-likelihood, cross-entropy).
    - Optionally converts membranes to cell instances and evaluates cell-level Dice, Jaccard, and 95th-percentile Hausdorff distance via `segmentation_utils.instance_segmentation.validate_test_evaluate_membrane2cell`.
  - Selects the best-performing checkpoint(s) for downstream prediction.

### 3. Inference on validation/test and running datasets

- **`3_test_segmentation.py`**  
  - Runs membrane segmentation on a held-out test set defined in the configuration file.  
  - Loads a single trained model, applies it to test volumes via `segmentation_utils.prediction.testing_seg_memb`, and saves membrane predictions to `./OutputData/<net>_testing/SegMemb`.  
  - Optionally converts membranes to cell instances using `validate_test_evaluate_membrane2cell`.

- **`3_run_segmentation.py`**  
  - Runs the trained network on a “running” (unlabelled or partially labelled) dataset, typically a full 4D time series for each embryo.  
  - Uses `segmentation_utils.prediction.running_seg_memb` to produce membrane segmentations and, if configured, immediately derives cell-instance segmentations.

### 4. Topological and semi-supervised training

These scripts implement the main methodological novelty: integrating topological constraints and semi-supervision into membrane segmentation.

- **`4_train_topologically.py`**  
  - Trains a membrane-segmentation model with an additional **topological loss** term.  
  - Uses persistent homology and a Wasserstein distance between predicted and ground-truth persistence diagrams (`train_utils.topological_func.wasserstein_distance_torch`) to penalize incorrect topology (e.g. missing or spurious cavities).  
  - Combines geometric and topological losses with intensity-based weighting to focus the penalty on membrane regions.

- **`4_train_enhancement.py`** and **`4_train_enhancement_trying_mp.py`**  
  - Enhance training using a combination of:
    - Binary (or regression) losses on membrane predictions.
    - Topological distances computed in parallel (multi-process) for improved efficiency (`train_utils.topological_func.multiple_process_4_calculate_ph_distance`).  
  - `4_train_enhancement_trying_mp.py` explores a multiprocessing training strategy where several worker processes share the same model and optimizer for topological loss computation.

- **`4_semi_train_segmentation.py`**  
  - Implements a **semi-supervised** training regime.  
  - Uses additional pseudo-labels and per-sample weights (`gt_weights`) to reflect confidence or prior biological knowledge (e.g. stages, cell counts).  
  - The main loss is still defined in `train_utils.criterions`, but reweighted by both class imbalance and per-sample weights.

### 5. Topology-aware validation for semi-supervised models

- **`5_validate_semi_supervised_topologically.py`**  
  - Validates a fixed semi-supervised model across a range of membrane thresholds, with explicit topological criteria.  
  - For each threshold it:
    - Runs membrane validation and computes both intensity-based losses and topological errors (e.g. difference in the number of holes);  
      this is again done via `validate_memb_seg_assembly`.  
    - Optionally recomputes cell-instance segmentations and evaluates Dice, Jaccard, and HD95 via `validate_cell_seg_assembly`.  
  - Reports the threshold that best matches the target topology and/or maximizes cell-level Dice, to be used as the final binarization rule.

### 6. Building lineage-consistent cell identity maps

These scripts connect segmentation outputs with known cell lineages to build unified “cell shape maps”.

- **`6_build_cell_shape_map.py`**  
  - Operates on per-embryo segmentations (`SegCell` volumes) together with  
    - manually annotated nuclei (`AnnotatedNuc` volumes) and  
    - a cell-lineage tree built from CD files (`lineage_gui_utils.lineage_tree.construct_celltree`).  
  - For each time point, assigns a **biological cell identity** (name) to each segmented cell by matching nuclei to segmentation labels and enforcing lineage consistency.  
  - Resolves ambiguous assignments and division events by inspecting local geometry and membrane predictions.  
  - Writes back updated `SegCell` volumes in which voxel labels correspond to stable cell identities across time.

- **`6_build_cell_shape_map_for_app.py`**  
  - A streamlined variant tailored to the application-facing data layout in `CellAppData`.  
  - Uses the same logic but reads and writes from the directories expected by the GUI application.

### 7. Cell morphological analysis

- **`7_cell_morphological_analysis.py`**  
  - Computes per-cell morphological descriptors for each embryo and time point from the unified `SegCell` volumes:  
    - volume (voxel count),  
    - surface area (via binary dilation and boundary extraction), and  
    - pairwise cell–cell contact areas.  
  - Stores these as per-time-point dictionaries (pickled) and then aggregates them into CSV tables via  
    `lineage_gui_utils.save_nuc_loc.save_the_morphological_and_nuc_location_file`, which also links in nuclear positions and physical voxel sizes.  
  - Provides the quantitative data used in the manuscript for analysing cell sizes, shapes, and contacts.

- **`7_cell_morphological_analysis_for_app.py`**  
  - Same computations as above, but adapted to the directory structure and resolutions used in the GUI application.

### 8. GUI data generation for cell- and fate-wise exploration

- **`8_generate_gui_data.py`**  
  - Generates data folders for interactive inspection with ITK-SNAP or custom GUI tools.  
  - For each embryo, calls `lineage_gui_utils.generate_gui.generate_cell_wise_gui_data` to copy raw 3D stacks, unified `SegCell` volumes, and statistics into a self-contained folder.  
  - Optionally generates **fate-wise** views by regrouping cells according to their terminal fates (e.g. muscle, neuron, skin) using `generate_fate_wise_from_cell_wise_gui_data`.  
  - Also creates a simple fate dictionary CSV for GUI-side decoding.

- **`8_generate_gui_data_for_app.py`**  
  - Application-oriented variant that uses the `CellAppData` layout and generates both cell-wise and fate-wise GUI datasets for specific embryos and segmentation methods.

---

## Configuration, data, and reproducibility

- **Configuration files**:  
  - All numbered scripts accept a `--cfg` argument (e.g. `TRAIN`, `MEMBRANE_VALIDATE`, `PREDICTION`) that points to a YAML entry handled by `para_config/parser.py`.  
  - These YAML entries define: data paths, embryo lists, network architecture, optimization hyper-parameters, augmentation pipelines, and which workflow step (training, validation, testing) to execute.

- **Randomness and GPU usage**:  
  - All training and validation scripts set NumPy and PyTorch random seeds (`integrated_args.seed`) and support both single- and multi-GPU execution.  
  - Multi-GPU support is implemented via `torch.nn.DataParallel`, with device selection controlled by `--gpu`.

- **Intermediate outputs**:  
  - Trained models are saved as `.pth` checkpoints containing iteration counters, network weights, and optimizer states.  
  - Segmentation outputs are stored as NIfTI volumes (`*_segMemb.nii.gz`, `*_segCell.nii.gz`) under `./OutputData` or user-specified roots.  
  - Morphological and contact statistics, as well as mapping dictionaries between segmentation labels and cell names, are written as pickled dictionaries and CSV files for downstream analysis.

---

## How this code supports the manuscript

- **Segmentation quality**: The `1_xx.py`, `3_xx.py`, and `4_xx.py` scripts implement the baseline and topology-enhanced networks whose membrane and cell-instance segmentation performance is reported in the paper.  
- **Topological regularization**: The persistent-homology-based losses in `4_train_topologically.py` and the enhancement scripts give a concrete implementation of the “topology-aware” training described in the methods section.  
- **Semi-supervision**: `4_semi_train_segmentation.py` and `5_validate_semi_supervised_topologically.py` realize the semi-supervised and topology-guided model selection experiments.  
- **Biological readouts**: The mapping and analysis steps (`6_xx.py`, `7_xx.py`, `8_xx.py`) provide the quantitative and visual outputs used to study cell shapes, contacts, and fates across development.

Together, these components form a coherent, reproducible pipeline from raw 4D microscopy data to biologically interpretable cell-level statistics and visualizations.
