# Store Sales Forecasting — Corporación Favorita (Ecuador)

End-to-end time series forecasting project: predicting daily sales for 54 stores and 33 product families using gradient boosting models, with a recursive multi-step forecasting pipeline and an interactive Streamlit dashboard.

**Dataset:** [Kaggle — Store Sales Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) (Corporación Favorita, a large Ecuadorian grocery retailer)

---

## Project Summary

Retailers need to know how much of each product to stock at each store, days or weeks in advance. This project builds a forecasting system that predicts daily sales 16 days into the future, broken down by store and product family, using 4.5 years of historical transaction data plus external signals (oil prices, holidays, promotions).

**Key results:**

| Method | RMSLE | Improvement over baseline |
|---|---|---|
| Naive baseline (same weekday last week) | 0.569 | — |
| XGBoost, one-shot validation | 0.379 | 33% better |
| **XGBoost, recursive forecast (realistic)** | **0.405** | **29% better** |

The final model improves on a naive "last week's number" forecast by roughly 29% in a realistic, production-style evaluation, while remaining robust across the full 16-day forecast horizon.

---

## Why This Project

This dataset was chosen deliberately over a simpler retail sales dataset because it includes the elements that make forecasting *hard* in the real world:

- **Multiple overlapping seasonalities** — weekly patterns, monthly payday effects, and yearly growth trends all happening at once
- **External shocks** — a real magnitude-7.8 earthquake struck Ecuador on April 16, 2016, visibly disrupting and then spiking sales as people stocked up on supplies
- **A macroeconomic signal** — Ecuador is an oil-dependent economy, and national oil prices show a measurable relationship with retail sales
- **1,782 separate time series** (54 stores × 33 product families) that must all be forecast simultaneously
- **A genuine multi-step forecasting problem** — predicting 16 days ahead, not just 1

These are the same categories of challenge faced in real retail, agricultural, and public-sector demand forecasting — which is what makes this a meaningful portfolio piece rather than a toy exercise.

---

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                      # Original Kaggle CSVs (not included — see Setup)
│   └── processed/                # Engineered features, predictions, dashboard data
├── notebooks/                    # Exploratory analysis (EDA, modeling walkthroughs)
├── src/
│   ├── features.py               # Feature engineering pipeline
│   ├── train.py                  # Model training & comparison (baseline / LightGBM / XGBoost)
│   ├── predict.py                # Recursive 16-day forecast generation
│   └── recursive_validation.py   # Realistic backtesting of the recursive pipeline
├── models/                       # Saved trained models
├── figures/                      # EDA and evaluation charts
└── app/
    └── app.py                    # Streamlit dashboard
```

---

## Methodology

### 1. Exploratory Data Analysis
Daily sales were aggregated and visualized across stores, product families, and time. This surfaced several patterns that directly informed feature engineering: a clear weekly cycle (weekend sales 30–40% higher than weekday sales), a complete sales blackout every December 25th (stores are closed), a strong upward trend over the 4.5-year period, and the April 2016 earthquake's effect on demand.

### 2. Feature Engineering
Features fall into four groups:
- **Calendar features** — day of week, week of year, month-start/end flags, a payday proxy (15th and last day of month)
- **External features** — national holiday flags (correctly handling "transferred" holidays, where the holiday is observed on a *different* date than the calendar would suggest), oil price (forward/backward filled for non-trading days)
- **Store features** — store type, cluster, city, state
- **Lag and rolling-window features** — sales 1/7/14/28 days ago, and 7-day and 28-day rolling mean/std, all computed with a strict shift to avoid leaking same-day information into the model

### 3. Modeling
Three models were compared on a held-out validation period (the last 16 days of the training set, chosen to exactly mirror the real test horizon): a naive baseline, LightGBM, and XGBoost.

A key finding during development: training directly on raw sales values produced poor results for LightGBM (worse than the naive baseline), because RMSLE penalizes proportional errors heavily and the sales distribution is highly right-skewed (a small number of high-volume products dominate the raw scale). **Training on `log1p(sales)` instead of raw sales** — aligning the training objective with the evaluation metric — fixed this and improved both models substantially.

### 4. Recursive Multi-Step Forecasting
The lag and rolling-window features depend on recent sales history. For the first forecast day, that history is real. For every day after that, "yesterday's sales" falls inside the forecast window itself and isn't known yet. This was solved with **recursive forecasting**: the model predicts one day, that prediction is written back into the feature table as if it were observed, lag/rolling features are recomputed, and the next day is predicted — repeated across all 16 days.

This approach has a well-known risk: forecast errors can compound across the horizon. To quantify that risk rather than assume it away, the same recursive process was run on the validation period (where true answers are known). The result: RMSLE rose only modestly across the horizon (from ~0.38 on day 1 to ~0.42–0.44 by day 9+), and the overall recursive RMSLE (0.405) was only 6.7% worse than the idealized one-shot RMSLE (0.379) — indicating the model is reasonably stable for multi-step use, largely because it leans on multi-day rolling averages rather than single-day lags.

### 5. Error Analysis
Forecast accuracy varies meaningfully by product family: high-volume, frequently-purchased categories (GROCERY I, DAIRY, BREAD/BAKERY, PRODUCE) are forecast with high accuracy (RMSLE 0.09–0.18), while low-volume, sporadically-purchased categories (LINGERIE, CELEBRATION, HARDWARE) are harder to predict (RMSLE 0.45–0.61) — a pattern consistent with how RMSLE penalizes proportional error on small numbers, and a realistic limitation worth flagging for any production use of this model.

---

## Dashboard

The Streamlit dashboard (`app/app.py`) lets a user explore the forecast interactively:
- Filter by store, by product family, or view national totals
- Compare recent historical sales against the 16-day forecast
- View breakdowns by product family and store type
- Inspect model performance metrics, including the error-accumulation chart by forecast day

---

## Business Use Cases

A forecast is only useful if it changes a decision. Below are four concrete examples of how this
model's output translates into operational actions, using real numbers pulled directly from the
16-day forecast.

### 1. Store-level inventory planning
A store manager needs to know how much stock to order for a specific product line. For **Store 44,
GROCERY I**, the model forecasts a 16-day total demand of **156,631 units/USD**, averaging **~9,790
per day**, with a visible jump around the Aug 19–20 and Aug 26–27 weekends (12,300–13,100 vs. a
weekday average closer to 8,000–9,700). Instead of ordering a flat daily quantity, the store can
front-load weekend stock and avoid both stockouts on Saturdays and overstock on Tuesdays.

![Weekend staffing use case](figures/10_usecase_weekend_staffing.png)

### 2. Weekend staffing and logistics
Aggregated across all 54 stores, forecasted weekend sales run **29% higher** than the weekday average
(936,808 vs. 723,930 USD/day). This is a direct, quantified input for scheduling: more checkout staff,
more shelf-restocking shifts, and earlier supplier deliveries ahead of Friday close — rather than
guessing based on general intuition that "weekends are busier."

### 3. Prioritizing restocking for perishables across stores
For a fast-turnover, perishable category like **DAIRY**, the model identifies which stores will see
the highest demand over the next 16 days — Store 44 (39,185), Store 45 (34,654), Store 49 (32,770),
Store 47 (32,198), and Store 3 (32,031) lead the list. A regional supply manager with limited
refrigerated transport capacity can use this ranking to prioritize delivery routes to the
highest-demand stores first, reducing the risk of empty shelves where it matters most.

### 4. Flagging overstock risk on slow-moving categories
On the other end, categories like **BOOKS** (23 units forecast over 16 days, system-wide) and
**BABY CARE** (68 units) show very low predicted demand. For categories this slow-moving, the
appropriate action isn't a precise forecast — it's a signal to **reduce shelf space and reorder
frequency**, freeing up capital and shelf space for faster-moving inventory. This also matches the
error analysis in `04_evaluation.ipynb`: these are exactly the categories where the model's accuracy
is weakest, so they're better handled with simple min-stock rules than with precise forecasts.

---



```bash
# 1. Clone the repo
git clone <your-repo-url>
cd store-sales-forecasting

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the dataset from Kaggle and place the CSVs in data/raw/
#    https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data

# 4. Build features
python src/features.py

# 5. Train and compare models
python src/train.py

# 6. Generate the final 16-day recursive forecast
python src/predict.py

# 7. (Optional) Re-run the recursive backtest
python src/recursive_validation.py

# 8. Launch the dashboard
streamlit run app/app.py
```

---

## Tech Stack

Python · pandas · NumPy · scikit-learn · LightGBM · XGBoost · Streamlit · Plotly · Matplotlib

---

## Author

Built by **Abeli** — Data Scientist | ICT & Statistics, TARURA | Masawika AI Lab

This project was built as a portfolio piece demonstrating an end-to-end data science workflow: data ingestion, feature engineering, model comparison, realistic multi-step forecast validation, error analysis, and deployment-ready dashboarding.
