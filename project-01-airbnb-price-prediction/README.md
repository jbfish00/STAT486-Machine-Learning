# Project 1: Airbnb Price Prediction – Kaggle-style Regression Competition

**Course:** STAT 486 – Statistical Machine Learning
**Team:** Matthew Blackley, Matthew Jensen, Orion Bowers, Jacob Fisher

## Overview

A Kaggle-style competition to predict Airbnb listing prices from listing features. The team explored multiple regression models individually and then collaborated to push performance further.

## Dataset

- **`train.csv`** – Training set with Airbnb listing features and prices
- **`test.csv`** – Held-out test set for final predictions
- **`sample_submission.csv`** – Submission format

## Key Features

| Feature | Importance |
|---------|------------|
| `longitude` / `latitude` | Location is the top predictor |
| `host_listings_count` | Host experience |
| `accommodates` | Listing capacity |
| `beds` / `bedrooms` | Size indicators |
| `availability` | Calendar availability |

## Models Explored

| Model | Notes |
|-------|-------|
| Lasso Regression | Best individual model; MAE **9.86** |
| KNN | Baseline comparison |
| KNN/Lasso Ensemble | Combined predictions |
| Random Forest | Various max_depth settings |

**Best result:** Lasso regression with MAE of **9.86** on held-out data.

## Files

- `Project_1.ipynb` – Main notebook with all individual model code and analysis
- `individual.py` – Python script version of individual model code
- `STAT_486_Proj_1_Individual.txt` – Individual submission report
- `STAT_486_Proj_1_Group.txt` – Group collaboration report
- `submission.csv` – Final competition predictions
- `train.csv`, `test.csv` – Competition data

## Individual vs. Group Work

Each team member submitted individual models first. The group then collaborated to see if ensemble or more complex approaches could beat the best individual model (Lasso). The group found that the Lasso model remained the top performer.
