# Egypt Used Car Price Prediction

Course project for **Introduction to Artificial Intelligence (CS366)**:
*Applications of Machine Learning in Solving Real-world Problems*.

## Problem
Predict the selling price (EGP) of a used car in Egypt from its brand, model, year,
kilometers driven, body type, transmission, fuel type, engine size and other listing details.
This is a **regression** problem.

## Project structure
```
data/        # data sources (see data/README.md)
notebooks/   # Google Colab / Jupyter notebooks
```

## Plan
1. Problem selection
2. Data acquisition: 35K Egyptian used-car listings from 2026 (Dubizzle, Hatla2ee, ContactCars)
3. Data preprocessing: missing values, encoding, scaling, outliers
4. Model building: compare several regression algorithms with cross-validation, then tune the best ones
5. Evaluation: MAE, RMSE, R², predicted vs. actual plots
6. Documentation: final report

## Results (held-out test set)
| Model | R² | MAPE | Within ±20% |
|---|---|---|---|
| Ensemble: tuned Random Forest + tuned XGBoost | 0.91 | 13.7% | 81% |

8 algorithms were compared with 5-fold cross-validation (Linear Regression, Ridge, KNN, Decision Tree,
Random Forest, Hist Gradient Boosting, XGBoost, LightGBM). Full details are in the notebook.

## Running
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aliahmed359radwan-del/egypt-used-car-price-prediction/blob/main/notebooks/Egypt_Used_Car_Price_Prediction.ipynb)

Click the badge, then **Runtime → Run all** (takes about 5–10 minutes).

## Data sources
See [`data/README.md`](data/README.md).
