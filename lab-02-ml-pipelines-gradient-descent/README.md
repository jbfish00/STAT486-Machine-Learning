# Lab 2: Scikit-learn Pipelines and Gradient Descent

**Course:** STAT 486 – Statistical Machine Learning

## Overview

Two-part lab: building production-quality ML pipelines with Scikit-learn, and implementing gradient descent from scratch to understand the optimization underlying linear regression.

## Part 1: Scikit-learn Pipelines (Ocean Temperature Prediction)

**Dataset:** California Cooperative Oceanic Fisheries Investigations (CalCOFI) oceanographic data
**Goal:** Predict water temperature (`T_degC`) from oceanographic features

| Section | Topic |
|---------|-------|
| Basic Pipeline | Imputation → Polynomial Features → StandardScaler → Linear Regression |
| Feature Importance | Extract and rank coefficients from a fitted pipeline |
| GridSearchCV | Tune KNN hyperparameters (impute strategy, poly degree, n_neighbors, weights) |
| RandomizedSearchCV | Faster alternative to GridSearchCV with comparable results |
| Advanced Pipeline | `ColumnTransformer` for mixed numeric + categorical features with one-hot encoding and feature selection |
| Best Predictions | Final model predictions on held-out data |

## Part 2: Gradient Descent from Scratch (Ice Cream Data)

- Implement a gradient descent algorithm in pure NumPy (no ML libraries)
- Apply to ice cream sales regression data with 4 features
- Compare gradient descent estimates to the closed-form normal equation solution

## Files

- `lab_02.py` – All pipeline and gradient descent code
- `lab-02-answers.txt` – Written answers to lab questions
- `ocean_data_newvalues.csv` – New data for final predictions
- `predictions.csv` – Predicted water temperatures for held-out data
- `README.md` – This file

## Skills Practiced

- Building and composing Scikit-learn `Pipeline` objects
- Hyperparameter tuning with `GridSearchCV` and `RandomizedSearchCV`
- Handling mixed data types with `ColumnTransformer`
- Implementing gradient descent using matrix operations in NumPy
