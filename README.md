# STAT 486 – Statistical Machine Learning

**BYU | Jacob Fisher**

This repository contains labs and group projects from STAT 486, a machine learning course at Brigham Young University. The course covers the full supervised and unsupervised ML workflow: building preprocessing pipelines, fitting and tuning models, interpreting predictions, and applying deep learning to real-world problems.

## Labs

| Folder | Topic |
|--------|-------|
| [lab-02-ml-pipelines-gradient-descent](lab-02-ml-pipelines-gradient-descent/) | Scikit-learn pipelines, GridSearchCV, RandomizedSearchCV, gradient descent from scratch |
| [lab-03-regularized-regression](lab-03-regularized-regression/) | Ridge and Lasso regression with cross-validated alpha tuning |
| [lab-04-classification-models](lab-04-classification-models/) | Classification algorithms and evaluation metrics |
| [lab-06-shap-dimensionality-reduction](lab-06-shap-dimensionality-reduction/) | SHAP explainability + PCA, t-SNE, and UMAP on Fashion MNIST |
| [lab-08-cluster-analysis](lab-08-cluster-analysis/) | K-Means and hierarchical clustering on baseball and text data |
| [lab-09-recommender-systems](lab-09-recommender-systems/) | Collaborative filtering (SVD, KNN, SlopeOne) for movie recommendations |

## Projects

| Folder | Topic |
|--------|-------|
| [project-01-airbnb-price-prediction](project-01-airbnb-price-prediction/) | Kaggle-style regression competition — Airbnb listing price prediction (best MAE: 9.86) |
| [project-02-image-classification-vgg16](project-02-image-classification-vgg16/) | Deep learning image classifier using VGG16 transfer learning (79.1% validation accuracy) |

## Skills Covered

- **Preprocessing:** Pipelines, imputation, polynomial features, scaling, one-hot encoding, ColumnTransformer
- **Regression:** Linear, Ridge (RidgeCV), Lasso (LassoCV), gradient descent
- **Classification:** Logistic regression, decision trees, random forests
- **Model Selection:** GridSearchCV, RandomizedSearchCV, cross-validation
- **Explainability:** SHAP (beeswarm, waterfall plots)
- **Dimensionality Reduction:** PCA, t-SNE, UMAP
- **Clustering:** K-Means, hierarchical clustering
- **Recommender Systems:** Collaborative filtering, matrix factorization (SVD)
- **Deep Learning:** Keras/TensorFlow, VGG16 transfer learning, data augmentation

## Environment

```bash
conda create --name stat486 python=3.10
conda activate stat486
pip install scikit-learn pandas numpy matplotlib seaborn shap umap-learn surprise tensorflow keras
```
