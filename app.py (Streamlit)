import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from data_utils import fetch_data, prepare_features, get_next_trading_day
from model import load_or_retrain
from optimize import optimize_portfolio

st.title("ETF Trading Model (TLT, GLD, SLV, TBT, VNQ)")

model, scaler_X, scaler_y, df, features, targets = load_or_retrain()

st.success(f"Model loaded/trained. Last data: {df.index[-1].date()}")

# Plot predicted vs actual on validation portion (~last 20%)
val_start = int(len(features) * 0.8)
X_val = scaler_X.transform(features.iloc[val_start:])
y_val_true = targets.iloc[val_start:]

model.eval()
with torch.no_grad():
    preds_scaled = []
    for i in range(len(X_val) - 30):
        seq = torch.tensor(X_val[i:i+30][None], dtype=torch.float32)
        pred = model(seq).numpy()
        preds_scaled.append(pred[0])
preds = scaler_y.inverse_transform(preds_scaled)
preds_df = pd.DataFrame(preds, columns=ETFS, index=targets.index[val_start+30:val_start+30+len(preds)])

fig, ax = plt.subplots(figsize=(10,6))
for etf in ETFS:
    ax.plot(targets.index[val_start+30:], preds_df[etf], label=f"Pred {etf}")
    ax.plot(targets.index[val_start+30:], y_val_true[etf].iloc[30:], label=f"Actual {etf}", linestyle='--')
ax.legend()
ax.set_title("Predicted vs Actual Returns (Validation Period)")
st.pyplot(fig)

# Forecast next day
latest_features = scaler_X.transform(features.iloc[-30:])[None]
latest_tensor = torch.tensor(latest_features, dtype=torch.float32)
with torch.no_grad():
    pred_scaled = model(latest_tensor).numpy()
pred_returns = scaler_y.inverse_transform(pred_scaled)[0]

cov = df[ETFS].pct_change().tail(252).cov().values  # 1-year cov approx

prev_w = np.array([0.0]*5)  # can persist in session state later
weights, actions = optimize_portfolio(pred_returns, prev_w, cov)

next_day = get_next_trading_day(datetime.now().date())

st.subheader(f"Allocation & Signals for Next Trading Day: {next_day}")

alloc_df = pd.DataFrame({
    'ETF': ETFS,
    'Predicted Return': pred_returns,
    'Weight': weights,
    'Action': actions
}).round(4)

st.table(alloc_df)

fig_pie, ax_pie = plt.subplots()
ax_pie.pie(weights, labels=ETFS, autopct='%1.1f%%')
ax_pie.set_title("Recommended Portfolio")
st.pyplot(fig_pie)

st.info("Disclaimer: This is educational/experimental. Not financial advice. Past performance ≠ future results.")
