# Egypt Used Car Price Prediction

Course project for **Introduction to Artificial Intelligence (CS366)**:
*Applications of Machine Learning in Solving Real-world Problems*.

## Problem
Predict the selling price (EGP) of a used car in Egypt from its brand, model, year,
kilometers driven, body type, transmission, fuel type, engine size and other listing details.
This is a **regression** problem.

## Project structure
```
data/        # datasets from Kaggle (see data/README.md for sources)
notebooks/   # Google Colab / Jupyter notebooks
```

## Plan
1. Problem selection
2. Data acquisition: public Egyptian used-car datasets from Kaggle
3. Data preprocessing: missing values, encoding, scaling, outliers
4. Model building: compare several regression algorithms with cross-validation, then tune the best ones
5. Evaluation: MAE, RMSE, R², predicted vs. actual plots
6. Documentation: final report

## Running
Open the notebook from `notebooks/` in Google Colab (File → Open notebook → GitHub tab, paste this repo's URL).

## Data sources
See [`data/README.md`](data/README.md).
