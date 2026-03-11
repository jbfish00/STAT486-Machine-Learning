# Lab 3: Regularized Regression – Ridge and Lasso

**Course:** STAT 486 – Statistical Machine Learning

## Overview

Apply Ridge and Lasso regularization to an ocean temperature prediction problem. Compare regularized models against each other and against an unregularized baseline to understand the trade-offs each method makes.

## Dataset

**California Cooperative Oceanic Fisheries Investigations (CalCOFI)**
Goal: Predict water temperature (`T_degC`) from numeric oceanographic features.

## Topics Covered

### Preprocessing Pipeline
- `SimpleImputer(strategy='mean')` for missing values
- `PolynomialFeatures(degree=2)` to capture nonlinear relationships
- `StandardScaler` to normalize features before regularization

### Ridge Regression (`RidgeCV`)
- 10-fold cross-validation over `np.logspace(-6, 6, 30)` alpha values
- Optimal alpha selection and test MSE evaluation
- Coefficient magnitude analysis (Ridge does **not** zero out coefficients)

### Lasso Regression (`LassoCV`)
- 10-fold cross-validation with default alpha grid
- Optimal alpha and test MSE
- Feature sparsity: count of coefficients driven to exactly 0

### Model Comparison
- Lasso vs. Ridge: which performs better and why?
- Regularized vs. unregularized linear regression

## Files

- `lab_03_code.py` – All regression and evaluation code
- `lab-03-answers.txt` – Written answers to analysis questions
- `README.md` – This file

## Key Findings

Lasso's automatic feature selection made it preferable for this dataset due to the presence of many polynomial features with low predictive value.
