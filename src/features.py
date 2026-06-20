"""
features.py
------------
Feature engineering pipeline for the Store Sales Time-Series Forecasting
project (Corporación Favorita, Ecuador - Kaggle dataset).

This module turns the raw transactional tables (train/test, stores, oil,
holidays, transactions) into a single model-ready feature table.

Author: Abeli (Masawika AI Lab) — Data Science Portfolio Project
"""

import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# 1. LOADING
# ---------------------------------------------------------------------------

def load_raw_data(data_dir: str = "data/raw"):
    """Load all raw CSV files into a dict of DataFrames."""
    train = pd.read_csv(f"{data_dir}/train.csv", parse_dates=["date"])
    test = pd.read_csv(f"{data_dir}/test.csv", parse_dates=["date"])
    stores = pd.read_csv(f"{data_dir}/stores.csv")
    oil = pd.read_csv(f"{data_dir}/oil.csv", parse_dates=["date"])
    holidays = pd.read_csv(f"{data_dir}/holidays_events.csv", parse_dates=["date"])
    transactions = pd.read_csv(f"{data_dir}/transactions.csv", parse_dates=["date"])

    return {
        "train": train,
        "test": test,
        "stores": stores,
        "oil": oil,
        "holidays": holidays,
        "transactions": transactions,
    }


# ---------------------------------------------------------------------------
# 2. OIL PRICE CLEANING
# ---------------------------------------------------------------------------

def clean_oil(oil: pd.DataFrame) -> pd.DataFrame:
    """
    Oil prices are only recorded on business days and have some NaNs.
    We reindex to every calendar day and forward/backward fill so every
    date in train/test has an oil price.
    """
    oil = oil.copy()
    full_range = pd.date_range(oil["date"].min(), oil["date"].max(), freq="D")
    oil = oil.set_index("date").reindex(full_range)
    oil.index.name = "date"
    oil["dcoilwtico"] = oil["dcoilwtico"].ffill().bfill()
    oil = oil.reset_index().rename(columns={"dcoilwtico": "oil_price"})
    return oil


# ---------------------------------------------------------------------------
# 3. HOLIDAY FLAGS
# ---------------------------------------------------------------------------

def build_holiday_flags(holidays: pd.DataFrame) -> pd.DataFrame:
    """
    The holidays_events table is messy: some holidays are 'Transferred'
    (moved to another date) and some are regional. We simplify to a
    single boolean 'is_holiday' flag per date, dropping transferred-away
    holidays and treating 'Transfer'/'Bridge'/'Additional' as real
    holidays (since people don't work / shopping patterns shift).
    """
    h = holidays.copy()

    # A holiday with transferred=True means the ORIGINAL date is not
    # actually observed as a holiday (it moved elsewhere) -> drop it.
    h = h[~((h["type"] == "Holiday") & (h["transferred"] == True))]

    # Keep one row per date (national level is enough for a portfolio
    # project; regional/local holidays add complexity with limited
    # extra predictive value).
    h["is_holiday"] = 1
    holiday_flags = (
        h.groupby("date")["is_holiday"].max().reset_index()
    )
    return holiday_flags


# ---------------------------------------------------------------------------
# 4. DATE FEATURES
# ---------------------------------------------------------------------------

def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek  # 0=Monday
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
    df["is_month_end"] = df["date"].dt.is_month_end.astype(int)

    # Payday effect: in Ecuador (and similarly in many economies incl.
    # Tanzania) public sector salaries are often paid on the 15th and
    # last day of the month, which is known to boost retail sales.
    df["is_payday"] = df["day"].isin([15]).astype(int) | df["is_month_end"]
    df["is_payday"] = df["is_payday"].astype(int)

    return df


# ---------------------------------------------------------------------------
# 5. LAG & ROLLING WINDOW FEATURES
# ---------------------------------------------------------------------------

def add_lag_features(df: pd.DataFrame, lags=(1, 7, 14, 28)) -> pd.DataFrame:
    """
    Create lag features per (store_nbr, family) series.
    df must be sorted by store_nbr, family, date.
    """
    df = df.sort_values(["store_nbr", "family", "date"]).copy()
    grp = df.groupby(["store_nbr", "family"])["sales"]
    for lag in lags:
        df[f"sales_lag_{lag}"] = grp.shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame, windows=(7, 28)) -> pd.DataFrame:
    """
    Rolling mean/std of sales, computed on lag_1 to avoid leakage
    (i.e. the rolling window never includes the day being predicted).
    """
    df = df.sort_values(["store_nbr", "family", "date"]).copy()
    grp = df.groupby(["store_nbr", "family"])["sales"]

    # shift(1) first so the current day's actual sales never leak in
    shifted = grp.shift(1)
    df["_shifted_sales"] = shifted

    for w in windows:
        df[f"sales_roll_mean_{w}"] = (
            df.groupby(["store_nbr", "family"])["_shifted_sales"]
            .transform(lambda s: s.rolling(window=w, min_periods=1).mean())
        )
        df[f"sales_roll_std_{w}"] = (
            df.groupby(["store_nbr", "family"])["_shifted_sales"]
            .transform(lambda s: s.rolling(window=w, min_periods=1).std())
        )

    df = df.drop(columns=["_shifted_sales"])
    return df


# ---------------------------------------------------------------------------
# 6. MASTER PIPELINE
# ---------------------------------------------------------------------------

def build_feature_table(raw: dict) -> pd.DataFrame:
    """
    Combine train (+ test, marked with a flag) with stores, oil, and
    holiday data, then engineer all features. Returns a single
    DataFrame ready for train/test splitting.
    """
    train = raw["train"].copy()
    test = raw["test"].copy()

    train["is_train"] = 1
    test["is_train"] = 0
    test["sales"] = np.nan  # unknown, to be predicted

    full = pd.concat([train, test], ignore_index=True, sort=False)

    # --- merge store metadata ---
    full = full.merge(raw["stores"], on="store_nbr", how="left")

    # --- merge oil price ---
    oil_clean = clean_oil(raw["oil"])
    full = full.merge(oil_clean, on="date", how="left")
    full["oil_price"] = full["oil_price"].ffill().bfill()

    # --- merge holiday flags ---
    holiday_flags = build_holiday_flags(raw["holidays"])
    full = full.merge(holiday_flags, on="date", how="left")
    full["is_holiday"] = full["is_holiday"].fillna(0).astype(int)

    # --- merge transactions (only meaningful for train period) ---
    full = full.merge(raw["transactions"], on=["date", "store_nbr"], how="left")

    # --- date features ---
    full = add_date_features(full)

    # --- lag + rolling features (computed across train+test combined
    #     so that test set lags can pull from the end of train) ---
    full = add_lag_features(full)
    full = add_rolling_features(full)

    # --- categorical encoding (simple label encoding for tree models) ---
    for col in ["family", "city", "state", "type"]:
        full[col] = full[col].astype("category")

    return full


def build_static_features(raw: dict) -> pd.DataFrame:
    """
    Build the part of the feature table that does NOT depend on lag/
    rolling sales values (store metadata, oil, holidays, date parts).
    This is reused both for full-table building and for recursive,
    day-by-day prediction.
    """
    train = raw["train"].copy()
    test = raw["test"].copy()
    train["is_train"] = 1
    test["is_train"] = 0
    test["sales"] = np.nan

    full = pd.concat([train, test], ignore_index=True, sort=False)
    full = full.merge(raw["stores"], on="store_nbr", how="left")

    oil_clean = clean_oil(raw["oil"])
    full = full.merge(oil_clean, on="date", how="left")
    full["oil_price"] = full["oil_price"].ffill().bfill()

    holiday_flags = build_holiday_flags(raw["holidays"])
    full = full.merge(holiday_flags, on="date", how="left")
    full["is_holiday"] = full["is_holiday"].fillna(0).astype(int)

    full = full.merge(raw["transactions"], on=["date", "store_nbr"], how="left")
    full = add_date_features(full)

    for col in ["family", "city", "state", "type"]:
        full[col] = full[col].astype("category")

    return full


def refresh_lag_features(full: pd.DataFrame, lags=(1, 7, 14, 28),
                          windows=(7, 28)) -> pd.DataFrame:
    """
    Recompute lag + rolling features from the current 'sales' column
    (which may contain a mix of real values and filled-in predictions).
    This is the function the recursive forecasting loop calls after
    each day's predictions are written back into 'sales'.
    """
    full = add_lag_features(full, lags=lags)
    full = add_rolling_features(full, windows=windows)
    return full


if __name__ == "__main__":
    raw = load_raw_data("data/raw")
    features = build_feature_table(raw)
    features.to_parquet("data/processed/features.parquet", index=False)
    print(f"Feature table built: {features.shape}")
    print(features.columns.tolist())
