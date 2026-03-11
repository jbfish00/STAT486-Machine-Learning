# Lab 9: Collaborative Filtering and Recommender Systems

**Course:** STAT 486 – Statistical Machine Learning

## Overview

Build and evaluate movie recommender systems using collaborative filtering. Uses a combination of MovieLens ratings and class-collected ratings to train and compare several recommendation algorithms.

## Dataset

- **`ratings_subset.csv`** – MovieLens rating subset (~1M ratings, 600 movies, 13,600+ users)
- **`class_ratings.csv`** – Ratings collected from class members (65 users)
- **`movies.csv`** – Movie ID to title mapping
- **`test.csv`** / **`training_ratings.csv`** – Competition train/test split

## Models Compared

| Model | RMSE |
|-------|------|
| SVD (Matrix Factorization) | 0.7807 |
| KNNWithMeans (k=10) | 0.8696 |
| BaselineOnly | 0.8324 |
| SlopeOne | 0.8285 |

Best SVD hyperparameters (via RandomizedSearchCV): `n_factors=100`, `n_epochs=40`, `lr_all=0.008`, `reg_all=0.06` → RMSE **0.759**

## Notebooks

- `RecomSys.ipynb` – Main notebook: model fitting, evaluation, and personalized recommendations
- `RecomSys-TF.ipynb` – TensorFlow-based recommender implementation

## Key Output

Top 10 personalized movie recommendations generated for each class member using the best SVD model. Example recommendations for Jacob Fisher include *Inception*, *Amélie*, *No Country for Old Men*, and *Eternal Sunshine of the Spotless Mind*.

## Files

- `RecomSys.ipynb` – Surprise-library collaborative filtering
- `RecomSys-TF.ipynb` – TensorFlow recommender
- `predictions.csv` / `submission.csv` – Competition predictions
- `recommendations_1.csv`, `recommendations_2.csv` – Saved recommendation lists

## Skills Practiced

- Collaborative filtering (user-based and item-based KNN)
- Matrix factorization with SVD
- Hyperparameter tuning for recommender systems
- Generating and evaluating personalized recommendations
