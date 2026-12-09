"""
Egypt Used Car Price Estimator: GUI (Gradio)

Run:  pip install -r requirements.txt
      python app.py

The first run downloads the data and trains the final model from the notebook
(tuned Random Forest + tuned XGBoost ensemble, about 2-4 minutes), then saves it to
egypt_used_car_price_model.pkl. Later runs load the saved model instantly.
"""
import os
import joblib
import numpy as np
import pandas as pd
import gradio as gr
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, TargetEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from xgboost import XGBRegressor

DATA_URL = "https://raw.githubusercontent.com/Ziad-Mahran/Egypt-Car-Market/main/Egypt_Used_Cars_clean.csv"
MODEL_PATH = "egypt_used_car_price_model.pkl"
REF_YEAR = 2026
RANDOM_STATE = 42

NUM = ["age", "kilometers", "km_per_year"]
LOW_CAT = ["transmission", "fuel_type", "body_type", "exterior_color", "payment_options", "source"]
HIGH_CAT = ["make", "make_model"]
FEATURES = NUM + LOW_CAT + HIGH_CAT

# Best hyperparameters found by RandomizedSearchCV in the notebook (Section 6)
RF_PARAMS = dict(n_estimators=200, max_features=0.7, min_samples_leaf=1, max_depth=None)
XGB_PARAMS = dict(n_estimators=500, learning_rate=0.03, max_depth=8, min_child_weight=1,
                  subsample=0.8, colsample_bytree=1.0)

# Typical error from the notebook's test set (Section 7)
TEST_MAPE = 13.7


def load_and_clean():
    """Same cleaning steps as Section 3 of the notebook."""
    df = pd.read_csv(DATA_URL).drop(columns=["listing_id", "url", "age"])
    df = df[df["condition"] == "Used"].drop(columns=["condition"]).drop_duplicates()
    df["age"] = (REF_YEAR - df["year"]).clip(lower=0)
    km = df["kilometers"].copy()
    in_thousands = (km >= 10) & (km < 1000) & (df["age"] > 2)
    dummy = (km < 10) & (df["age"] > 2)
    km[in_thousands] = km[in_thousands] * 1000
    km[dummy] = np.nan
    df["kilometers"] = km
    df = df[df["kilometers"].isna() | (df["kilometers"] <= 1_000_000)]
    df = df[(df["price"] >= 50_000) & (df["price"] <= 20_000_000)]
    df["kilometers"] = df["kilometers"].fillna(df.groupby("age")["kilometers"].transform("median"))
    df["kilometers"] = df["kilometers"].fillna(df["kilometers"].median())
    df["make_model"] = df["make"] + " " + df["model"]
    df["km_per_year"] = df["kilometers"] / df["age"].clip(lower=1)
    return df.reset_index(drop=True)


def build_model():
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("low_cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), LOW_CAT),
        ("high_cat", TargetEncoder(random_state=RANDOM_STATE), HIGH_CAT),
    ])
    ensemble = VotingRegressor([
        ("rf", RandomForestRegressor(n_jobs=-1, random_state=RANDOM_STATE, **RF_PARAMS)),
        ("xgb", XGBRegressor(n_jobs=-1, random_state=RANDOM_STATE, **XGB_PARAMS)),
    ])
    return TransformedTargetRegressor(
        regressor=Pipeline([("pre", pre), ("model", ensemble)]),
        func=np.log1p, inverse_func=np.expm1,
    )


print("Loading data...")
df = load_and_clean()
if os.path.exists(MODEL_PATH):
    print("Loading saved model...")
    model = joblib.load(MODEL_PATH)
else:
    print("Training the model (first run only, takes a few minutes)...")
    model = build_model().fit(df[FEATURES], df["price"])
    joblib.dump(model, MODEL_PATH, compress=3)
    print(f"Saved {MODEL_PATH}")


# ---------------------------------------------------------------- GUI ----
def models_for(make):
    return sorted(df.loc[df["make"] == make, "model"].unique())


def most_common_model(make):
    return df.loc[df["make"] == make, "model"].value_counts().index[0]


MAKES = df["make"].value_counts()
MAKES = sorted(MAKES[MAKES >= 20].index)  # brands with enough listings to be reliable
FUELS = df["fuel_type"].value_counts().index.tolist()
BODIES = ["Unknown"] + sorted(b for b in df["body_type"].unique() if b != "Unknown")


def estimate(make, model_name, year, kilometers, transmission, fuel_type, body_type):
    if not make or not model_name:
        return "Please choose a brand and a model.", ""
    age = max(REF_YEAR - int(year), 0)
    kilometers = float(kilometers or 0)
    car = pd.DataFrame([{
        "age": age, "kilometers": kilometers, "km_per_year": kilometers / max(age, 1),
        "transmission": transmission, "fuel_type": fuel_type, "body_type": body_type,
        "exterior_color": "Unknown", "payment_options": "Not specified", "source": "dubizzle",
        "make": make, "make_model": f"{make} {model_name}",
    }])[FEATURES]
    price = float(model.predict(car)[0])
    low, high = price * (1 - TEST_MAPE / 100), price * (1 + TEST_MAPE / 100)

    result = (f"## Estimated price: {price:,.0f} EGP\n"
              f"Likely range: **{low:,.0f} – {high:,.0f} EGP** (the model's average error is about {TEST_MAPE}%)")

    similar = df[(df["make"] == make) & (df["model"] == model_name) & (df["year"].between(year - 1, year + 1))]
    if len(similar) >= 3:
        market = (f"**Market check:** {len(similar)} similar listings ({make} {model_name}, "
                  f"{int(year) - 1}–{int(year) + 1}) in the data, median price **{similar['price'].median():,.0f} EGP** "
                  f"(range {similar['price'].quantile(0.1):,.0f} – {similar['price'].quantile(0.9):,.0f}).")
    else:
        market = (f"**Market check:** only {len(similar)} similar listings in the data, "
                  "so treat this estimate with extra care.")
    return result, market


with gr.Blocks(title="Egypt Used Car Price Estimator") as demo:
    gr.Markdown("# 🚗 Egypt Used Car Price Estimator\n"
                "Enter the car's details to estimate its market price in Egypt (2026 listings from "
                "Dubizzle, Hatla2ee and ContactCars). Model: tuned Random Forest + XGBoost ensemble.")
    with gr.Row():
        with gr.Column():
            make_in = gr.Dropdown(MAKES, value="Hyundai", label="Brand")
            model_in = gr.Dropdown(models_for("Hyundai"), value="Elantra", label="Model")
            year_in = gr.Slider(1980, 2027, value=2019, step=1, label="Year")
            km_in = gr.Number(value=120_000, label="Kilometers", minimum=0)
        with gr.Column():
            trans_in = gr.Radio(["Automatic", "Manual"], value="Automatic", label="Transmission")
            fuel_in = gr.Dropdown(FUELS, value="Benzine", label="Fuel type")
            body_in = gr.Dropdown(BODIES, value="Unknown", label="Body type ('Unknown' if not sure)")
            btn = gr.Button("Estimate price", variant="primary")
    out_price = gr.Markdown()
    out_market = gr.Markdown()

    make_in.change(lambda m: gr.Dropdown(choices=models_for(m), value=most_common_model(m)), make_in, model_in)
    inputs = [make_in, model_in, year_in, km_in, trans_in, fuel_in, body_in]
    btn.click(estimate, inputs, [out_price, out_market])

if __name__ == "__main__":
    demo.launch()
