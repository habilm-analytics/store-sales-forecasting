"""
predict.py
----------
Generates the final 16-day forecast for the real Kaggle test set
(2017-08-16 to 2017-08-31) using recursive (multi-step) forecasting.

WHY RECURSIVE FORECASTING IS NEEDED:
Our model relies heavily on lag/rolling features (e.g. "sales 1 day
ago", "average sales over the last 7 days"). For the first test day
(Aug 16) these can be computed from real historical sales. But for
Aug 17 onward, "yesterday's sales" is itself inside the forecast
horizon and is not yet known. Recursive forecasting solves this by
predicting one day at a time and feeding each day's prediction back
into the feature table as if it were observed, so the next day's lag
features can be computed.

This is the standard approach for multi-step time series forecasting
with lag-based ML models, and it comes with a well-known trade-off:
forecast errors from early days can propagate and compound into later
days. We quantify this effect in the evaluation notebook.

Author: Abeli (Masawika AI Lab) — Data Science Portfolio Project
"""

import numpy as np
import pandas as pd
import joblib
import sys

sys.path.insert(0, "src")
from features import load_raw_data, build_static_features, refresh_lag_features
from train import FEATURE_COLS, prepare_xy


def recursive_forecast(full: pd.DataFrame, model, cats: dict) -> pd.DataFrame:
    """
    full: the static feature table (output of build_static_features),
          covering both train and test rows, with 'sales' = NaN for
          test rows.
    model: trained model that predicts log1p(sales).
    cats: category mappings from training (for consistent encoding).

    Returns the same table with test-row 'sales' filled in with
    recursive predictions.
    """
    full = full.copy()
    test_dates = sorted(full.loc[full["is_train"] == 0, "date"].unique())

    print(f"Forecasting {len(test_dates)} days recursively...")

    for i, d in enumerate(test_dates, start=1):
        # Recompute lag/rolling features using whatever is currently
        # in 'sales' (real values for train, predictions for already
        # forecasted test days, NaN for future test days).
        full = refresh_lag_features(full)

        day_mask = full["date"] == d
        day_rows = full.loc[day_mask].copy()

        for col in FEATURE_COLS:
            if "lag" in col or "roll" in col:
                day_rows[col] = day_rows[col].fillna(0)

        X_day, _, _ = prepare_xy(day_rows, fit_categories=cats)
        pred_log = model.predict(X_day)
        pred = np.clip(np.expm1(pred_log), 0, None)

        full.loc[day_mask, "sales"] = pred
        print(f"  Day {i}/{len(test_dates)} ({pd.Timestamp(d).date()}) done — "
              f"mean predicted sales: {pred.mean():.1f}")

    return full


if __name__ == "__main__":
    raw = load_raw_data("data/raw")
    static = build_static_features(raw)

    model = joblib.load("models/xgboost_model.pkl")
    cats = joblib.load("models/category_mappings.pkl")

    forecasted = recursive_forecast(static, model, cats)

    test_results = forecasted[forecasted["is_train"] == 0][
        ["id", "date", "store_nbr", "family", "sales"]
    ].rename(columns={"sales": "predicted_sales"})

    test_results.to_csv("data/processed/final_predictions.csv", index=False)
    print(f"\nSaved {len(test_results)} predictions to data/processed/final_predictions.csv")

    # Kaggle submission format
    submission = forecasted[forecasted["is_train"] == 0][["id", "sales"]].rename(
        columns={"sales": "sales"}
    )
    submission.to_csv("data/processed/kaggle_submission.csv", index=False)
    print("Saved Kaggle-format submission to data/processed/kaggle_submission.csv")
