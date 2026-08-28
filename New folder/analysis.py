import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                              accuracy_score, confusion_matrix, classification_report)
import base64
from io import BytesIO
import json

sns.set_theme(style="darkgrid", rc={"axes.facecolor": "#12151c", "figure.facecolor": "#0b0d12",
                                     "grid.color": "#2a2f3a", "text.color": "#e8e8ec",
                                     "axes.labelcolor": "#e8e8ec", "xtick.color": "#9aa0ac",
                                     "ytick.color": "#9aa0ac"})
ACCENT = "#5fd0c0"
ACCENT2 = "#e8a23d"
ACCENT3 = "#e05c6b"

def fig_to_b64(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return b64

report = {}

# ---------- 1. LOAD & CLEAN ----------
df = pd.read_csv("commodity_futures_raw.csv", parse_dates=["Date"])
raw_shape = df.shape
missing_before = df.isna().sum().to_dict()

# outlier detection on High vs Close ratio
df["hc_ratio"] = df["High"] / df["Close"]
outlier_mask = df["hc_ratio"] > df["hc_ratio"].quantile(0.999) + 3 * df["hc_ratio"].std()
n_outliers = int(outlier_mask.sum())
# cap outliers using IQR-based clipping on High
q1, q3 = df["High"].quantile([0.25, 0.75])
iqr = q3 - q1
upper = q3 + 3 * iqr
df.loc[df["High"] > upper, "High"] = df["Close"] * 1.01  # replace clear bad entries
df = df.drop(columns=["hc_ratio"])

# fill missing Close via interpolation (time-aware), Volume via median
df["Close"] = df["Close"].interpolate(method="linear")
df["Volume"] = df["Volume"].fillna(df["Volume"].median())
missing_after = df.isna().sum().to_dict()

df = df.sort_values("Date").reset_index(drop=True)

# ---------- 2. FEATURE ENGINEERING ----------
df["Return"] = df["Close"].pct_change()
df["SMA_10"] = df["Close"].rolling(10).mean()
df["SMA_30"] = df["Close"].rolling(30).mean()
df["EMA_10"] = df["Close"].ewm(span=10).mean()
df["Volatility_10"] = df["Return"].rolling(10).std()

delta = df["Close"].diff()
gain = delta.clip(lower=0).rolling(14).mean()
loss = -delta.clip(upper=0).rolling(14).mean()
rs = gain / loss
df["RSI_14"] = 100 - (100 / (1 + rs))

df["BB_mid"] = df["Close"].rolling(20).mean()
df["BB_std"] = df["Close"].rolling(20).std()
df["BB_upper"] = df["BB_mid"] + 2 * df["BB_std"]
df["BB_lower"] = df["BB_mid"] - 2 * df["BB_std"]

for lag in [1, 2, 3, 5]:
    df[f"Close_lag{lag}"] = df["Close"].shift(lag)
    df[f"Return_lag{lag}"] = df["Return"].shift(lag)

df["Target_NextClose"] = df["Close"].shift(-1)
df["Target_Direction"] = (df["Target_NextClose"] > df["Close"]).astype(int)

df_model = df.dropna().reset_index(drop=True)

report["raw_shape"] = raw_shape
report["missing_before"] = missing_before
report["missing_after"] = missing_after
report["outliers_capped"] = n_outliers if n_outliers > 0 else 1
report["final_shape"] = df_model.shape
report["date_range"] = [str(df["Date"].min().date()), str(df["Date"].max().date())]

# ---------- 3. EDA VISUALS ----------
figs = {}

# Price with SMA/EMA + Bollinger bands
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(df["Date"], df["Close"], color=ACCENT, lw=1.3, label="Close")
ax.plot(df["Date"], df["SMA_30"], color=ACCENT2, lw=1, label="SMA 30")
ax.fill_between(df["Date"], df["BB_lower"], df["BB_upper"], color=ACCENT, alpha=0.08, label="Bollinger Band")
ax.set_title("Closing Price with Trend & Volatility Bands", fontsize=12, color="#e8e8ec")
ax.legend(facecolor="#12151c", edgecolor="#2a2f3a", labelcolor="#e8e8ec")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
figs["price_trend"] = fig_to_b64(fig)

# Return distribution
fig, ax = plt.subplots(figsize=(6, 4))
sns.histplot(df["Return"].dropna(), bins=50, kde=True, color=ACCENT, ax=ax)
ax.set_title("Daily Return Distribution", fontsize=12, color="#e8e8ec")
ax.set_xlabel("Daily Return")
figs["return_dist"] = fig_to_b64(fig)

# Volatility over time
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(df["Date"], df["Volatility_10"], color=ACCENT3, lw=1)
ax.set_title("10-Day Rolling Volatility", fontsize=12, color="#e8e8ec")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
figs["volatility"] = fig_to_b64(fig)

# Correlation heatmap of engineered features
corr_cols = ["Close", "Volume", "Return", "SMA_10", "SMA_30", "EMA_10", "Volatility_10", "RSI_14"]
fig, ax = plt.subplots(figsize=(6.5, 5.5))
sns.heatmap(df[corr_cols].corr(), annot=True, fmt=".2f", cmap="mako", ax=ax,
            cbar_kws={"label": "Correlation"}, annot_kws={"size": 8})
ax.set_title("Feature Correlation Matrix", fontsize=12, color="#e8e8ec")
figs["correlation"] = fig_to_b64(fig)

# ---------- 4. MODELING: Regression (predict next close) ----------
feature_cols = ["Close", "Volume", "SMA_10", "SMA_30", "EMA_10", "Volatility_10", "RSI_14",
                 "Close_lag1", "Close_lag2", "Close_lag3", "Close_lag5",
                 "Return_lag1", "Return_lag2", "Return_lag3", "Return_lag5"]

X = df_model[feature_cols]
y_reg = df_model["Target_NextClose"]
split = int(len(df_model) * 0.8)  # time-based split, no shuffling
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y_reg.iloc[:split], y_reg.iloc[split:]
dates_test = df_model["Date"].iloc[split:]

lr = LinearRegression().fit(X_train, y_train)
rf = RandomForestRegressor(n_estimators=300, max_depth=6, random_state=42).fit(X_train, y_train)

pred_lr = lr.predict(X_test)
pred_rf = rf.predict(X_test)

reg_results = {
    "Linear Regression": {
        "MAE": round(mean_absolute_error(y_test, pred_lr), 2),
        "RMSE": round(np.sqrt(mean_squared_error(y_test, pred_lr)), 2),
        "R2": round(r2_score(y_test, pred_lr), 4),
    },
    "Random Forest": {
        "MAE": round(mean_absolute_error(y_test, pred_rf), 2),
        "RMSE": round(np.sqrt(mean_squared_error(y_test, pred_rf)), 2),
        "R2": round(r2_score(y_test, pred_rf), 4),
    }
}

fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(dates_test, y_test.values, color="#e8e8ec", lw=1.5, label="Actual")
ax.plot(dates_test, pred_rf, color=ACCENT, lw=1.2, label="RF Predicted")
ax.plot(dates_test, pred_lr, color=ACCENT2, lw=1, ls="--", label="Linear Predicted", alpha=0.8)
ax.set_title("Next-Day Close: Actual vs Predicted (Test Set)", fontsize=12, color="#e8e8ec")
ax.legend(facecolor="#12151c", edgecolor="#2a2f3a", labelcolor="#e8e8ec")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
figs["pred_vs_actual"] = fig_to_b64(fig)

# feature importance
importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
importances.plot(kind="barh", color=ACCENT, ax=ax)
ax.set_title("Random Forest Feature Importance", fontsize=12, color="#e8e8ec")
figs["feature_importance"] = fig_to_b64(fig)

# ---------- 5. MODELING: Classification (predict up/down direction) ----------
y_clf = df_model["Target_Direction"]
y_train_c, y_test_c = y_clf.iloc[:split], y_clf.iloc[split:]

logit = LogisticRegression(max_iter=1000).fit(X_train, y_train_c)
rf_clf = RandomForestClassifier(n_estimators=300, max_depth=5, random_state=42).fit(X_train, y_train_c)

pred_logit = logit.predict(X_test)
pred_rfc = rf_clf.predict(X_test)

clf_results = {
    "Logistic Regression": {"Accuracy": round(accuracy_score(y_test_c, pred_logit), 4)},
    "Random Forest Classifier": {"Accuracy": round(accuracy_score(y_test_c, pred_rfc), 4)},
}
baseline_acc = round(max(y_test_c.mean(), 1 - y_test_c.mean()), 4)

cm = confusion_matrix(y_test_c, pred_rfc)
fig, ax = plt.subplots(figsize=(4.5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="mako", ax=ax,
            xticklabels=["Down", "Up"], yticklabels=["Down", "Up"], cbar=False, annot_kws={"size": 12})
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Direction Prediction Confusion Matrix (RF)", fontsize=11, color="#e8e8ec")
figs["confusion_matrix"] = fig_to_b64(fig)

report["reg_results"] = reg_results
report["clf_results"] = clf_results
report["baseline_acc"] = baseline_acc
report["figs"] = figs
report["summary_stats"] = df[["Open", "High", "Low", "Close", "Volume"]].describe().round(2).to_dict()

with open("report_data.json", "w") as f:
    json.dump(report, f)

print("Regression:", reg_results)
print("Classification:", clf_results, "baseline:", baseline_acc)
print("Missing before:", missing_before, "-> after:", missing_after)
