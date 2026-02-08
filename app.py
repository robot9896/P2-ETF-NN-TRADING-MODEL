import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import torch
from datetime import datetime
from data_utils import fetch_data, prepare_features, get_next_trading_day
from model import load_or_retrain, predict_ensemble
from optimize import optimize_portfolio

st.title("ETF Trading Model (TLT, GLD, SLV, TBT, VNQ)")

# Load or retrain
gru_model, xgb_models, scaler_X, scaler_y, df, features, targets = load_or_retrain()

st.success(f"Model loaded/trained. Last data: {df.index[-1].date()}")

# Debug
st.subheader("Debug: Data Download Status")
st.write("Downloaded columns:", df.columns.tolist())
st.write("DataFrame shape:", df.shape)
if df.empty:
    st.error("yfinance returned empty DataFrame. Likely temporary Yahoo Finance issue or rate limit on Streamlit Cloud.")
elif not any(etf in df.columns for etf in ['TLT', 'GLD', 'SLV', 'TBT', 'VNQ']):
    st.warning("No ETF columns found. Partial or failed download. Check logs.")
else:
    st.info("Some data downloaded successfully.")

# Plot predicted vs actual on validation portion (~last 20%)
val_start = int(len(features) * 0.8)
X_val = scaler_X.transform(features.iloc[val_start:])
y_val_true = targets.iloc[val_start:]

gru_model.eval()
with torch.no_grad():
    preds_scaled = []
    for i in range(len(X_val) - 30):
        seq = torch.tensor(X_val[i:i+30][None], dtype=torch.float32)
        pred = gru_model(seq).numpy()
        preds_scaled.append(pred[0])
preds = scaler_y.inverse_transform(preds_scaled)
preds_df = pd.DataFrame(preds, columns=targets.columns, index=targets.index[val_start+30:val_start+30+len(preds)])

fig, ax = plt.subplots(figsize=(10,6))
for etf in targets.columns:
    ax.plot(targets.index[val_start+30:], preds_df[etf], label=f"Pred {etf}")
    ax.plot(targets.index[val_start+30:], y_val_true[etf].iloc[30:], label=f"Actual {etf}", linestyle='--')
ax.legend()
ax.set_title("Predicted vs Actual Returns (Validation Period)")
st.pyplot(fig)

# Metrics
metrics = {}
for etf in targets.columns:
    actual = y_val_true[etf].iloc[30:].values
    pred = preds_df[etf].values
    mae = np.mean(np.abs(pred - actual))
    dir_acc = np.mean(np.sign(pred) == np.sign(actual)) * 100
    corr = np.corrcoef(pred, actual)[0,1] if len(pred) > 1 else np.nan
    metrics[etf] = {'MAE': mae, 'Dir Acc (%)': dir_acc, 'Correlation': corr}

st.subheader("Prediction Metrics (Validation)")
st.table(pd.DataFrame(metrics).T.round(4))

# Forecast next day
latest_features = features.iloc[-1:]  # last row for prediction (ensemble uses last timestep)
final_pred = predict_ensemble(gru_model, xgb_models, scaler_X, scaler_y, latest_features)

cov = df[targets.columns].pct_change().tail(252).cov().values

prev_w = np.array([0.0] * len(final_pred))  # assume zero for first run
weights, actions = optimize_portfolio(final_pred, prev_w, cov)

next_day = get_next_trading_day(datetime.now().date())

st.subheader(f"Allocation & Signals for Next Trading Day: {next_day}")

alloc_df = pd.DataFrame({
    'ETF': targets.columns,
    'Predicted Return': final_pred,
    'Weight': weights,
    'Action': actions
}).round(4)

st.table(alloc_df)

fig_pie, ax_pie = plt.subplots()
ax_pie.pie(weights, labels=targets.columns, autopct='%1.1f%%')
ax_pie.set_title("Recommended Portfolio")
st.pyplot(fig_pie)

st.info("Disclaimer: This is educational/experimental. Not financial advice. Past performance ≠ future results.")
