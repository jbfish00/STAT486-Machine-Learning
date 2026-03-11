# Lab 6: SHAP Explainability and Dimensionality Reduction

**Course:** STAT 486 – Statistical Machine Learning

## Overview

Two-part lab: using SHAP values to explain a Random Forest text classifier, and applying dimensionality reduction techniques (PCA, t-SNE, UMAP) to image data.

## Part 1: SHAP – Explainable AI for SMS Spam Detection

**Dataset:** UCI SMS Spam Collection (ham vs. spam classification)

- Text vectorization with `TfidfVectorizer` (min_df=100, custom stopwords)
- Random Forest classifier (`n_estimators=200`, `criterion='gini'`, `max_depth=10`)
- SHAP analysis using `TreeExplainer`:
  - **Beeswarm plot**: top features driving spam vs. ham predictions
  - **Waterfall plots**: individual explanations for true positives, true negatives, false positives, and false negatives
- F1 score evaluation on train and test sets

## Part 2: Dimensionality Reduction – Fashion MNIST

**Dataset:** Fashion MNIST (70,000 images of 10 clothing categories, 784 features each)

| Technique | What Was Explored |
|-----------|-------------------|
| **PCA** | 2D projection, variance explained, 85% threshold, Random Forest on PCA features |
| **t-SNE** | Perplexity values 5, 30, 50 — impact on cluster separation and compute time |
| **UMAP** | Neighbor values 10, 50, 75 — impact on local vs. global structure |

- Compared Random Forest accuracy and training speed on full vs. PCA-reduced data

## Files

- `lab.py` – SHAP analysis code (Part 1)
- `lab_pt2.py` – Dimensionality reduction code (Part 2)
- `answers.txt` – Written answers to analysis questions
- `stopwords.txt` – Custom stopword list for TF-IDF
- `sms_spam_collection/` – SMS spam dataset
- `README.md` – This file

## Skills Practiced

- SHAP values for model interpretability (tree-based models)
- PCA for linear dimensionality reduction
- t-SNE and UMAP for nonlinear embedding and visualization
- Evaluating trade-offs between accuracy and computational efficiency
