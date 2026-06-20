"""
train.py
--------
Trains and compares baseline, LightGBM, and XGBoost models for the
Store Sales Time-Series Forecasting project, using RMSLE (the metric
used by the original Kaggle competition) as the evaluation criterion.

Validation strategy: the last 16 days of the training period are held
out as an internal validation set, matching exactly the 16-day horizon
of the real test set. This lets us estimate true test performance
before generating final predictions.

Author: Abeli (Masawika AI Lab) — Data Science Portfolio Project
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import mean_squared_log_error


FEATURE_COLS = [
    "store_nbr", "family", "onpromotion", "city", "state", "type",
    "cluster", "oil_price", "is_holiday", "year", "month", "day",
    "day_of_week", "is_weekend", "week_of_year", "is_month_start",
    "is_month_end", "is_payday",
    "sales_lag_1", "sales_lag_7", "sales_lag_14", "sales_lag_28",
    "sales_roll_mean_7", "sales_roll_std_7",
    "sales_roll_mean_28", "sales_roll_std_28",
]

CAT_COLS = ["family", "city", "state", "type"]


def rmsle(y_true, y_pred):
    """
    Root Mean Squared Log Error — the official competition metric.
    Predictions and targets are clipped at 0 because sales cannot be
    negative and log() is undefined for negative numbers.
    """
    y_pred = np.clip(y_pred, 0, None)
    y_true = np.clip(y_true, 0, None)
    return np.sqrt(mean_squared_log_error(y_true, y_pred))


def time_based_split(full: pd.DataFrame, val_days: int = 16):
    """Split train rows into train/validation by date, holding out the
    last `val_days` days as validation (mirrors the real test horizon)."""
    train = full[full["is_train"] == 1].copy()
    val_start = train["date"].max() - pd.Timedelta(days=val_days - 1)

    tr = train[train["date"] < val_start].copy()
    va = train[train["date"] >= val_start].copy()
    return tr, va


def prepare_xy(df: pd.DataFrame, fit_categories: dict = None):
    """
    Encode categorical columns as integer codes (tree models need
    numeric input). If fit_categories is provided, reuse the same
    category->code mapping (important for validation/test sets so
    codes stay consistent with training).
    """
    df = df.copy()
    categories = fit_categories or {}

    for col in CAT_COLS:
        if col not in categories:
            categories[col] = df[col].astype("category").cat.categories
        df[col] = pd.Categorical(df[col], categories=categories[col]).codes

    X = df[FEATURE_COLS]
    y = df["sales"] if "sales" in df.columns else None
    return X, y, categories


def train_lightgbm(X_train, y_train, X_val, y_val):
    model = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=7,
        min_child_samples=50,
        min_split_gain=0.01,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=0.1,
        reg_lambda=0.5,
        random_state=42,
        verbosity=-1,
        n_jobs=-1,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="rmse",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    return model


def train_xgboost(X_train, y_train, X_val, y_val):
    model = xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        early_stopping_rounds=50,
        eval_metric="rmse",
        enable_categorical=False,
        n_jobs=-1,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    return model


if __name__ == "__main__":
    full = pd.read_parquet("data/processed/features_full.parquet")
    tr, va = time_based_split(full, val_days=16)

    # Fill NaN lag/rolling features (early-history rows) with 0 —
    # tree models handle this reasonably, and missing history is a
    # real and meaningful signal (new/young product-store combos).
    for col in FEATURE_COLS:
        if "lag" in col or "roll" in col:
            tr[col] = tr[col].fillna(0)
            va[col] = va[col].fillna(0)

    X_train, y_train, cats = prepare_xy(tr)
    X_val, y_val, _ = prepare_xy(va, fit_categories=cats)

    print(f"Train: {X_train.shape}, Val: {X_val.shape}")

    # --- Baseline: naive forecast using lag_7 (same weekday last week) ---
    baseline_pred = va["sales_lag_7"].fillna(0).clip(lower=0)
    baseline_rmsle = rmsle(y_val, baseline_pred)
    print(f"\nBaseline (lag_7 naive) RMSLE: {baseline_rmsle:.4f}")

    # --- Train on log1p(sales) instead of raw sales ---
    # RMSLE penalizes relative/percentage errors, especially on small
    # values (e.g. predicting 3 instead of 0 hurts a lot in log-space).
    # Training directly on log1p(sales) with plain RMSE loss aligns
    # the model's objective much more closely with the competition
    # metric than training on raw sales.
    y_train_log = np.log1p(y_train)
    y_val_log = np.log1p(y_val)

    # --- LightGBM (log-target) ---
    lgb_model = train_lightgbm(X_train, y_train_log, X_val, y_val_log)
    lgb_pred = np.expm1(lgb_model.predict(X_val))
    lgb_rmsle = rmsle(y_val, lgb_pred)
    print(f"LightGBM (log-target) RMSLE: {lgb_rmsle:.4f}")

    # --- XGBoost (log-target) ---
    xgb_model = train_xgboost(X_train, y_train_log, X_val, y_val_log)
    xgb_pred = np.expm1(xgb_model.predict(X_val))
    xgb_rmsle = rmsle(y_val, xgb_pred)
    print(f"XGBoost (log-target) RMSLE: {xgb_rmsle:.4f}")

    # --- Save models ---
    import joblib
    joblib.dump(lgb_model, "models/lightgbm_model.pkl")
    joblib.dump(xgb_model, "models/xgboost_model.pkl")
    joblib.dump(cats, "models/category_mappings.pkl")

    print("\nModels saved to models/")
    print("\nNote: models are trained on log1p(sales) and predictions")
    print("must be inverse-transformed with expm1() before use.")
