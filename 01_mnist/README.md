# 🔢 Project 1 — MNIST CNN Foundations

## Overview
CNN built from scratch to classify handwritten digits (0–9).
This is **Phase 1** of a health AI portfolio — learning core
Deep Learning concepts before applying them to medical imaging.

## Results
| Metric | Value |
|--------|-------|
| Test Accuracy | **99%** |
| Val Accuracy | **99.17%** |
| Total errors | **64 / 10,000** |
| Parameters | 1,701,578 |

## Key Concepts Learned
- CNN architecture (Conv2d, BatchNorm, ReLU, MaxPool, Dropout)
- Data loading & label matching (train + test)
- Mean/std computed on train only → no data leakage
- Training loop : forward → loss → backward → step
- Evaluation : confusion matrix, precision, recall, F1
- **Grad-CAM** : explainability directly reusable on RSNA/ISIC

## Run
```bash
pip install torch torchvision matplotlib scikit-learn
python etape_01_setup.py       # verify environment
python etape_02_data_exploration.py  # EDA
python etape_03_preprocessing.py     # normalization + dataloaders
python etape_04_architecture.py      # CNN model
python etape_05_training.py          # training loop
python etape_06_evaluation.py        # metrics
python etape_07_gradcam.py           # explainability
```