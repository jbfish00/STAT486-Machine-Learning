# Project 2: Image Classification with VGG16 Deep Learning

**Course:** STAT 486 – Statistical Machine Learning
**Team:** Matthew Blackley, Matthew Jensen, Orion Bowers, Jacob Fisher

## Overview

A deep learning image classification competition. The team built a Keras model on top of the pre-trained VGG16 base, adding custom layers and applying data augmentation to maximize validation accuracy.

## Architecture

**Base:** VGG16 (pre-trained ImageNet weights, frozen)

**Added layers:**
- Custom dense layers on top of VGG16 output
- Dropout for regularization
- Final softmax output for multi-class classification

## Results

| Metric | Value |
|--------|-------|
| Training Accuracy | 83.25% |
| Validation Accuracy | **79.14%** |
| Epochs | 10 |
| Training Time | ~1 hour |

## Techniques Explored

| Technique | Outcome |
|-----------|---------|
| Data augmentation (flips, rotations, zoom) | Significant accuracy improvement |
| Early stopping | Reduced overfitting and training time |
| Batch size tuning | Marginal effect |
| Dropout variation | No improvement |
| PyTorch implementation (Matthew Blackley) | Lower accuracy than Keras |
| Random Forest on image features | Lower accuracy |

## Files

- `Proj2_code.py` – Final model code (VGG16 + custom layers + data augmentation)
- `Proj2_Report.txt` – Individual report (Part 1)
- `Proj2_Report_pt2.txt` – Individual report (Part 2)
- `Proj2_Group_Report.txt` – Group collaboration report
- `VG116Epoch10Try2.csv`, `VG116Epoch11.csv` – Submission attempts
- `final_submission.csv` – Final competition submission
- `extracted_images/` – Test images for prediction

## Team Contributions

- **Orion Bowers** – Base model code and architecture
- **Jacob Fisher** – Data augmentation code and model variations
- **Matthew Blackley** – PyTorch implementation and Random Forest exploration
- **Matthew Jensen** – Hyperparameter suggestions
