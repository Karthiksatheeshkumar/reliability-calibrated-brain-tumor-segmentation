# Reliability-Calibrated Brain Tumor Segmentation Under Missing MRI Modalities

**M.Tech Project – Computer Science and Engineering**  
**Sree Chitra Thirunal College of Engineering, Thiruvananthapuram**  
**Academic Year: 2026–2027**

## 1. Project Overview

Magnetic Resonance Imaging (MRI) is widely used for brain tumor analysis and segmentation. Common MRI modalities include FLAIR, T1, T1ce, and T2. However, in practical clinical situations, one or more modalities may be unavailable.

This project investigates brain tumor segmentation under missing MRI modalities and the estimation of prediction reliability. The objective is to develop a segmentation framework that can process different combinations of available MRI modalities and estimate the reliability of its predictions.

The project uses a 3D deep learning approach with modality prompting, cross-modality prompt learning, and reliability-aware fusion.

## 2. Objectives

- Develop a 3D U-Net-based brain tumor segmentation framework.
- Investigate segmentation when one or more MRI modalities are missing.
- Implement modality-specific prompt learning.
- Explore cross-modality prompt learning.
- Incorporate reliability estimation into the segmentation framework.
- Evaluate segmentation performance across different modality combinations.
- Analyze the ability of the reliability component to identify potentially unreliable predictions.

## 3. Dataset

The project uses the **BraTS 2018 dataset**.

The dataset contains four MRI modalities:

- FLAIR
- T1
- T1ce
- T2

The segmentation targets are:

- Whole Tumor (WT)
- Tumor Core (TC)
- Enhancing Tumor (ET)

The project dataset contains 285 cases, divided into training, validation, and testing subsets.

| Subset | Number of cases |
|---|---:|
| Training | 199 |
| Validation | 43 |
| Testing | 43 |
| Total | 285 |

Preprocessed image volumes and segmentation masks are stored in NumPy archive format for model training and evaluation.

**Dataset note:** The original dataset is not included in this GitHub repository. Users must obtain it through an authorized source and follow its applicable usage and redistribution terms.

## 4. Methodology

The implemented experimental workflow includes:

1. Dataset preparation and preprocessing.
2. Baseline 3D U-Net training.
3. MC-Prompt backbone training.
4. Cross-modality prompt learning.
5. Reliability-aware segmentation and fusion.
6. Evaluation under different missing-modality combinations.
7. Reliability and failure-detection analysis.

The framework evaluates 15 non-empty combinations of the four MRI modalities.

## 5. Repository Structure

```text
reliability-calibrated-brain-tumor-segmentation/
│
├── configs/
│   └── dataset.yaml
│
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── models/
│   ├── training/
│   └── test scripts
│
├── evaluate_all_combinations.py
├── test_setup.py
└── README.md
```

The repository contains the source code, configuration files, and selected project scripts.

Large datasets and trained model checkpoints are maintained separately and are not included in this GitHub repository.

## 6. Evaluation

Segmentation performance is evaluated using Dice similarity for Whole Tumor, Tumor Core, and Enhancing Tumor.

Reliability estimation is evaluated using metrics including:

- AUROC
- AUPRC
- Brier score
- Expected Calibration Error (ECE)

The evaluation also investigates failure detection across different MRI modality combinations.

## 7. Implementation Environment

The project is developed using:

- Python
- PyTorch
- NumPy
- Medical image preprocessing tools
- 3D convolutional neural networks

The exact dependency versions and execution instructions will be documented as the implementation is finalized.

## 8. Current Project Status

The project includes:

- Dataset preprocessing and split preparation.
- Baseline 3D U-Net implementation and evaluation.
- MC-Prompt backbone implementation.
- Cross-modality prompt learning.
- Reliability-aware segmentation experiments.
- Missing-modality evaluation.
- Reliability and failure-detection analysis.
- Additional experimental comparisons.

Further experiments and report preparation are part of the ongoing M.Tech project work.

## 9. Author and Guidance

**Student:** S Karthik  
**Department:** Computer Science and Engineering  
**Institution:** Sree Chitra Thirunal College of Engineering, Thiruvananthapuram  

**Project Guide:** Haripriya B S  
**Project Coordinator:** Ammu Archa

---

*This repository is maintained as part of the M.Tech project for the academic year 2026–2027.*
