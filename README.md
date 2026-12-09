# 🚗 Egypt Used Car Price Prediction

Course project for **Introduction to Artificial Intelligence (CS366)**:
*Applications of Machine Learning in Solving Real-world Problems*.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aliahmed359radwan-del/egypt-used-car-price-prediction/blob/main/notebooks/Egypt_Used_Car_Price_Prediction.ipynb)

![GUI screenshot](images/gui.png)

## Problem
Pricing a used car in Egypt is hard: prices changed fast after 2023, and the same model and year can be listed at
very different prices. This project predicts the **fair market price (EGP)** of a used car from its listing details
(brand, model, year, kilometers, transmission, fuel type, body type, ...).
It is a **supervised regression** problem.

## Data
- **35,394 real listings from 2026**, collected from Egypt's three biggest car marketplaces:
  **Dubizzle**, **Hatla2ee** and **ContactCars**
- Source: [Ziad-Mahran/Egypt-Car-Market](https://github.com/Ziad-Mahran/Egypt-Car-Market)
  (loaded directly from the original repository; see [`data/README.md`](data/README.md))
- After cleaning: **33,011 used cars**

## Preprocessing
| Problem in the data | Fix |
|---|---|
| ID / URL columns | Dropped |
| ~2,200 new cars | Kept used cars only |
| Duplicate listings | Removed |
| Kilometers written in thousands (`250` = 250,000 km), 913 listings | Multiplied by 1,000 |
| Dummy kilometers (e.g. `1`), 359 listings | Set to missing, filled with the median for the same car age |
| Impossible kilometers (> 1M) and fake prices (< 50K or > 20M EGP) | Removed |
| Skewed prices | Models trained on **log(price)**, results reported in EGP |
| 1,300+ car models | Combined into `make_model` and **target-encoded** |

New features: `age`, `km_per_year`, `make_model`.

## Models
8 algorithms compared with **5-fold cross-validation**:

| Model | CV R² | CV MAE (EGP) |
|---|---|---|
| Random Forest | 0.895 | 171,720 |
| XGBoost | 0.891 | 180,730 |
| LightGBM | 0.891 | 187,079 |
| Hist Gradient Boosting | 0.887 | 189,752 |
| Decision Tree | 0.862 | 208,908 |
| KNN | 0.812 | 256,016 |
| Ridge | 0.749 | 291,965 |
| Linear Regression | 0.749 | 292,013 |

The top two different families (Random Forest = bagging, XGBoost = boosting) were tuned with
`RandomizedSearchCV`, and their **average (ensemble)** gave the best result.

## Results (held-out 20% test set)
| Metric | Value |
|---|---|
| R² | **0.91** (0.96 on log-price) |
| Average error (MAPE) | **13.7%** |
| Median error | ~50,000 EGP |
| Predictions within ±20% of the real price | **81%** |

Most important features: **car model, age, brand, kilometers**.

## GUI
A Gradio app: choose brand, model, year, kilometers, transmission, fuel and body type → get the estimated price,
a likely range, and the median price of similar real listings.

- **In Colab:** open the notebook and run it all; the app appears at the end (Section 10) with a public link.
- **On your computer:**
  ```bash
  pip install -r requirements.txt
  python app.py
  ```
  The first run trains the model (a few minutes) and saves it; then open http://127.0.0.1:7860.

## Project structure
```
notebooks/Egypt_Used_Car_Price_Prediction.ipynb   # full project: data → cleaning → EDA → models → evaluation → GUI
app.py                                            # standalone GUI app
requirements.txt
data/README.md                                    # data sources
images/gui.png
```

## Limitations & future work
- Listing prices are asking prices, not final sale prices.
- Condition details (original paint "fabrika", accidents, scratches) are not in the data. Future work: extract them
  from Arabic listing descriptions with NLP.
- Prices in Egypt change fast, so the model should be retrained with fresh listings regularly.
