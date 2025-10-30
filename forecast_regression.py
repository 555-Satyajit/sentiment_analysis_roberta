# forecast_regression.py
"""
Forecast next month's average customer satisfaction using regression models
(LinearRegression, Ridge, RandomForest) — no ARIMA/Prophet.

Input: feedback_with_roberta_sentiment.csv OR cleaned_feedback.csv (script will adapt)
Output: monthly_satisfaction.csv, forecast_next_month.csv, forecast_plot.png
"""

import os
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

# ---------------- USER SETTINGS ----------------
CSV_IN = "feedback_with_roberta_sentiment.csv"  # if not present, try cleaned_feedback.csv merged with probs
OUT_DIR = "regression_insights"
FORECAST_HORIZON = 1   # months ahead to forecast (1)
LAG_FEATURES = [1, 2]  # lag months to use as features
RANDOM_SEED = 42
# ------------------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(RANDOM_SEED)

# --- 1) Load data ---
if os.path.exists(CSV_IN):
    df = pd.read_csv(CSV_IN, parse_dates=["date"] if "date" in pd.read_csv(CSV_IN, nrows=0).columns else None)
else:
    # fallback: try cleaned_feedback.csv and load sentiment columns if available
    df = pd.read_csv("cleaned_feedback.csv")
    # expect there is a separate probs CSV; user should generate feedback_with_roberta_sentiment.csv beforehand
    raise SystemExit(f"Please create '{CSV_IN}' with columns: date (optional), positive, negative, neutral.")

# --- 2) compute satisfaction score and monthly aggregation ---
# create numeric satisfaction score in range 0-10
if "positive" not in df.columns or "negative" not in df.columns:
    raise SystemExit("Input CSV must contain 'positive' and 'negative' probability columns.")

df["sentiment_score"] = df["positive"] - df["negative"]      # in [-1,1]
df["satisfaction_0_10"] = ((df["sentiment_score"] + 1) / 2) * 10

# Ensure a date column; if missing, create pseudo-months (document this in report)
if "date" not in df.columns or pd.isnull(df["date"]).all():
    # distribute rows across 12 months ending this month (demo mode)
    n = len(df)
    months = pd.date_range(end=pd.Timestamp.today(), periods=12, freq="M")
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    df["date"] = [months[i * len(months) // n] for i in range(n)]
    df = df.sort_values("date").reset_index(drop=True)
    pseudo_dates = True
else:
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    pseudo_dates = False

# monthly aggregation
df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
monthly = df.groupby("month").agg(count=("satisfaction_0_10","size"),
                                  mean_satisfaction=("satisfaction_0_10","mean")).reset_index()
monthly = monthly.sort_values("month").reset_index(drop=True)

# save monthly table
monthly.to_csv(os.path.join(OUT_DIR,"monthly_satisfaction.csv"), index=False)
print("Saved monthly_satisfaction.csv, rows:", len(monthly))

# If not enough months, stop
if len(monthly) < max(LAG_FEATURES) + 3:
    raise SystemExit("Not enough monthly periods to build lag features. Need at least (max lag + 3) months.")

# --- 3) create features for regression ---
# time index (0,1,2,...)
monthly["t"] = np.arange(len(monthly))
# cyclical month features (optional, useful if seasonality exists)
monthly["month_num"] = monthly["month"].dt.month
monthly["month_sin"] = np.sin(2 * np.pi * monthly["month_num"] / 12)
monthly["month_cos"] = np.cos(2 * np.pi * monthly["month_num"] / 12)

# lag features
for lag in LAG_FEATURES:
    monthly[f"lag_{lag}"] = monthly["mean_satisfaction"].shift(lag)

# drop rows with NaN due to lags
monthly_feat = monthly.dropna().reset_index(drop=True)

# features and target
feature_cols = ["t","month_sin","month_cos"] + [f"lag_{l}" for l in LAG_FEATURES]
X = monthly_feat[feature_cols].values
y = monthly_feat["mean_satisfaction"].values

print("Feature columns:", feature_cols)
print("Training rows:", len(X))

# --- 4) Train/test split: use last month as test (common for time series) ---
train_X, train_y = X[:-FORECAST_HORIZON], y[:-FORECAST_HORIZON]
test_X, test_y = X[-FORECAST_HORIZON:], y[-FORECAST_HORIZON:]

# --- 5) Define models ---
models = {
    "Linear": LinearRegression(),
    "Ridge": Ridge(alpha=1.0, random_state=RANDOM_SEED),
    "RandomForest": RandomForestRegressor(n_estimators=200, random_state=RANDOM_SEED)
}

results = {}
for name, model in models.items():
    model.fit(train_X, train_y)
    pred_train = model.predict(train_X)
    pred_test = model.predict(test_X)
    mae = mean_absolute_error(test_y, pred_test)
    rmse = math.sqrt(mean_squared_error(test_y, pred_test))
    results[name] = {"model": model, "mae": mae, "rmse": rmse, "pred_test": float(pred_test[0])}
    print(f"{name}: test MAE={mae:.4f}, RMSE={rmse:.4f}, pred_next={pred_test[0]:.4f}")

# --- 6) Choose best model by MAE (lower better) ---
best_name = min(results.keys(), key=lambda k: results[k]["mae"])
best_model = results[best_name]["model"]
print("Best model by MAE:", best_name)

# --- 7) Forecast next month (iterative if horizon>1) ---
# We'll build a function that creates features for the next time step(s)
last_row = monthly_feat.iloc[-1].copy()  # last row used for training (has lag values)
forecast_steps = FORECAST_HORIZON
preds = []
cur_row = last_row.copy()

for step in range(1, forecast_steps + 1):
    # compute next t and month features
    next_t = cur_row["t"] + 1
    # month sin/cos rotate by step
    next_month_idx = (cur_row["month_num"] % 12) + 1  # basic increment
    next_month_sin = math.sin(2 * math.pi * next_month_idx / 12)
    next_month_cos = math.cos(2 * math.pi * next_month_idx / 12)
    # prepare lag features: lag_1 is previous mean (we'll use last predicted when stepping)
    lag_vals = []
    # for iterative forecast, we need previous predictions for lags
    # maintain a small list of previous mean_satisfaction values (start with actuals)
    if step == 1:
        prev_vals = list(monthly_feat["mean_satisfaction"].values[-max(LAG_FEATURES):])
    # shift and append predicted
    # build input vector in same order as feature_cols
    lag_inputs = []
    for lag in LAG_FEATURES:
        # the lag value is the value from 'lag' months ago relative to the predicted month
        # for iterative forecasting, pick from prev_vals from the end
        if lag <= len(prev_vals):
            lag_inputs.append(prev_vals[-lag])
        else:
            lag_inputs.append(prev_vals[0])  # fallback
    X_next = np.array([next_t, next_month_sin, next_month_cos] + lag_inputs).reshape(1,-1)
    y_next = best_model.predict(X_next)[0]
    preds.append(float(y_next))
    # update prev_vals for next step
    prev_vals.append(y_next)
    cur_row["t"] = next_t
    cur_row["month_num"] = next_month_idx
    # note: month_sin/cos updated implicitly if needed

# Convert predicted mean satisfaction (0-10) to table
last_month = monthly_feat["month"].iloc[-1]
pred_month = last_month + pd.DateOffset(months=1)
forecast_df = pd.DataFrame({
    "month": [pred_month],
    "pred_mean_satisfaction": preds
})
forecast_df.to_csv(os.path.join(OUT_DIR, "forecast_next_month.csv"), index=False)
print("Saved forecast_next_month.csv")

# --- 8) Plot historic + forecast ---
plt.figure(figsize=(10,5))
plt.plot(monthly["month"], monthly["mean_satisfaction"], marker='o', label="historic mean")
plt.axvline(monthly_feat["month"].iloc[-1], color='gray', linestyle='--')
plt.scatter([pred_month], preds, color='red', label=f"forecast ({best_name})")
plt.title("Monthly satisfaction and next-month forecast")
plt.xlabel("Month"); plt.ylabel("Satisfaction (0-10)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR,"forecast_plot.png"), dpi=150)
plt.close()
print("Saved forecast_plot.png in", OUT_DIR)

# --- 9) Print final metrics and predicted value ---
print("\nModel metrics (on hold-out last month):")
for name,m in results.items():
    print(f"{name} -> MAE: {m['mae']:.4f}, RMSE: {m['rmse']:.4f}, pred_next: {m['pred_test']:.4f}")

print("\nFINAL forecast for next month (by best model):", preds)
