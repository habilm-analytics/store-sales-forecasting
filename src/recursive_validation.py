"""
recursive_validation.py
------------------------
Re-runs the validation evaluation, but this time using RECURSIVE
forecasting instead of one-shot prediction with real lag features.

Purpose: the RMSLE reported in train.py (0.3792 for XGBoost) was
computed using TRUE historical sales for lag/rolling features — a
favorable, "one-shot" scenario that does not reflect how the model
will actually be used at inference time (where days 2-16 must rely on
the model's own earlier predictions).

This script masks out the sales values for the last 16 days of the
training period (exactly like the real test set), then runs the same
recursive forecasting loop used in predict.py. Comparing this RMSLE to
the one-shot RMSLE quantifies the real-world cost of multi-step
forecasting (error accumulation).

Author: Abeli (Masawika AI Lab) — Data Science Portfolio Project
"""

import numpy as np
import pandas as pd
import joblib
import sys

sys.path.insert(0, "src")
from features import load_raw_data, build_static_features, refresh_lag_features
from train import FEATURE_COLS, prepare_xy, rmsle


def make_pseudo_test_split(raw: dict, val_days: int = 16):
    """
    Recreate the train/test structure, but using the last `val_days`
    days of the REAL train set as a pseudo-test set (so we know the
    ground truth and can score it).
    """
    train = raw["train"].copy()
    val_start = train["date"].max() - pd.Timedelta(days=val_days - 1)

    pseudo_train = train[train["date"] < val_start].copy()
    pseudo_val = train[train["date"] >= val_start].copy()
    ground_truth = pseudo_val[["id", "date", "store_nbr", "family", "sales"]].copy()

    # Mirror predict.py's expectations: a "test" set with no sales known
    pseudo_test = pseudo_val.drop(columns=["sales"]).copy()

    raw_pseudo = dict(raw)
    raw_pseudo["train"] = pseudo_train
    raw_pseudo["test"] = pseudo_test
    # Also restrict transactions so no future info leaks in
    raw_pseudo["transactions"] = raw["transactions"][
        raw["transactions"]["date"] < val_start
    ].copy()

    return raw_pseudo, ground_truth


def recursive_forecast(full: pd.DataFrame, model, cats: dict) -> pd.DataFrame:
    full = full.copy()
    test_dates = sorted(full.loc[full["is_train"] == 0, "date"].unique())

    for i, d in enumerate(test_dates, start=1):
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
        print(f"  Day {i}/{len(test_dates)} ({pd.Timestamp(d).date()}) forecasted")

    return full


if __name__ == "__main__":
    raw = load_raw_data("data/raw")
    raw_pseudo, ground_truth = make_pseudo_test_split(raw, val_days=16)

    static = build_static_features(raw_pseudo)
    model = joblib.load("models/xgboost_model.pkl")
    cats = joblib.load("models/category_mappings.pkl")

    print("Running recursive forecast on held-out validation period...")
    forecasted = recursive_forecast(static, model, cats)

    val_preds = forecasted[forecasted["is_train"] == 0][
        ["id", "date", "store_nbr", "family", "sales"]
    ].rename(columns={"sales": "predicted_sales"})

    merged = ground_truth.merge(
        val_preds, on=["id", "date", "store_nbr", "family"], how="left"
    )

    overall_rmsle = rmsle(merged["sales"], merged["predicted_sales"])
    print(f"\n=== RECURSIVE validation RMSLE: {overall_rmsle:.4f} ===")
    print("(Compare to one-shot validation RMSLE: 0.3792)")

    # Error by day-ahead, to show accumulation effect
    merged["days_ahead"] = (merged["date"] - merged["date"].min()).dt.days + 1
    merged["log_err"] = np.abs(
        np.log1p(merged["predicted_sales"].clip(lower=0)) - np.log1p(merged["sales"])
    )
    by_horizon = merged.groupby("days_ahead").apply(
        lambda g: np.sqrt(np.mean(g["log_err"] ** 2)), include_groups=False
    )
    print("\nRMSLE by forecast horizon (day 1 = Aug 1, recursive):")
    print(by_horizon)

    merged.to_csv("data/processed/recursive_validation_results.csv", index=False)
    by_horizon.to_csv("data/processed/rmsle_by_horizon.csv", header=["rmsle"])
    print("\nSaved detailed results.")
