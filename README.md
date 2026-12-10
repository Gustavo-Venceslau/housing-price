# Housing Price Prediction

## Overview
Machine learning project that predicts median house values using the California Housing dataset
(~20k districts, from [ageron/handson-ml2](https://github.com/ageron/handson-ml2)). It covers data
preprocessing (stratified split by income, imputation, custom feature engineering, scaling, one-hot
encoding), model training with hyperparameter search, and evaluation on a held-out test set.

## Installation
```bash
git clone https://github.com/Gustavo-de-Almeida/housing-price.git
cd housing-price
pip install -r requirements.txt
```

## Usage
Train the Random Forest and save it to `random_forest_model.joblib`:

```bash
python train/train.py
```

Train the SVR and evaluate it on the test set:

```bash
python test_SVM_model.py
```

Compare all models (downloads the dataset on first run and writes `results.json`):

```bash
python evaluate_models.py
```

## Model comparison
Stratified 80/20 split (`random_state=42`): 16,512 training and 4,128 test samples. RMSE and MAE are in US$.

| Model | Test RMSE | Test MAE | R² | 95% CI (RMSE) | 10-fold CV RMSE |
|---|---|---|---|---|---|
| **Random Forest** (GridSearchCV) | **47,873** | **31,811** | **0.824** | 45,893 – 49,774 | 49,579 ± 1,854 |
| Linear Regression (baseline) | 66,913 | 49,235 | 0.656 | 64,745 – 69,014 | 69,104 ± 2,880 |
| SVR (RandomizedSearchCV) | 68,366 | 47,809 | 0.641 | 65,945 – 70,705 | 70,358 ± 3,259 |
| Decision Tree (baseline) | 69,365 | 45,040 | 0.631 | 66,578 – 72,044 | 71,630 ± 2,914 |

Best hyperparameters: Random Forest `n_estimators=30, max_features=8`; SVR `kernel=linear, C=1000`.

The Random Forest reduces test RMSE by ~28% compared to the linear baseline. The unpruned Decision Tree
overfits (train RMSE 0 vs. test RMSE ~69k).
