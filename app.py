import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import torch
import numpy as np
from datetime import datetime
from data_utils import fetch_data, prepare_features, get_next_trading_day
from model import load_or_retrain
from optimize import optimize_portfolio

st.title("ETF Trading Model (TLT, GLD, SLV, TBT, VNQ)")

# Load or retrain - with debug output
try:
    model, scaler_X, scaler_y, df, features, targets = load_or_retrain()

    st.success(f"Model loaded/trained. Last data date: {df.index[-1].date() if not df.empty else 'No data'}")

    # Debug prints from step 2 - show in UI and logs
    st.subheader("Debug: Data Download Status")
    st.write("Downloaded columns:", df.columns.tolist())
    st.write("DataFrame shape:", df.shape)
    if df.empty:
        st.error("No data was downloaded. Check logs or API quota.")
    elif not any(etf in df.columns for etf in ['TLT', 'GLD', 'SLV', 'TBT', 'VNQ']):
        st.warning("No ETF columns found (TLT/GLD/SLV/TBT/VNQ missing). Partial or failed download.")
    else:
        st.info("Some data downloaded successfully.")

except Exception as e:
    st.error(f"Error during load/retrain: {str(e)}")
    st.info("Common causes: data fetch failed, no valid rows after cleaning, scaler issue on empty/NaN data.")

# If we got past the load, continue with plots and forecast
if 'df' in locals() and not df.empty and 'targets' in locals() and not targets.empty:
    # Plot predicted vs actual returns + cumulative returns
    try:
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
        preds_df = pd.DataFrame(preds, columns=targets.columns, index=targets.index[val_start+30:val_start+30+len(preds)])

        # Metrics
        metrics = {}
        for etf in targets.columns:
            actual = y_val_true[etf].iloc[30:].values
            pred = preds_df[etf].values
            mae = np.mean(np.abs(pred - actual))
            dir_acc = np.mean(np.sign(pred) == np.sign(actual)) * 100
            corr = np.corrcoef(pred, actual)[0,1] if len(pred) > 1 else np.nan
            metrics[etf] = {'MAE': round(mae, 6), 'Dir Acc (%)': round(dir_acc, 1), 'Correlation': round(corr, 3)}

        st.subheader("Prediction Performance Metrics (Validation Period)")
        metrics_df = pd.DataFrame(metrics).T
        st.table(metrics_df)

        # Plot 1: Daily returns
        fig1, ax1 = plt.subplots(figsize=(12, 6))
        for etf in targets.columns:
            ax1.plot(targets.index[val_start+30:], preds_df[etf], label=f"Pred {etf}", alpha=0.7)
            ax1.plot(targets.index[val_start+30:], y_val_true[etf].iloc[30:], label=f"Actual {etf}", linestyle='--', alpha=0.7)
        ax1.legend()
        ax1.set_title("Predicted vs Actual Daily Returns (Validation Period)")
        ax1.set_ylabel("Daily Return")
        ax1.grid(True, alpha=0.3)
        st.pyplot(fig1)

        # Plot 2: Cumulative returns (better for drift/tracking)
        cum_actual = y_val_true.iloc[30:].cumsum()
        cum_pred = preds_df.cumsum()

        fig2, ax2 = plt.subplots(figsize=(12, 6))
        for etf in targets.columns:
            ax2.plot(cum_pred.index, cum_pred[etf], label=f"Pred Cum {etf}", linewidth=1.8)
            ax2.plot(cum_actual.index, cum_actual[etf], label=f"Actual Cum {etf}", linestyle='--', linewidth=1.2)
        ax2.legend()
        ax2.set_title("Cumulative Predicted vs Actual Returns (Validation Period)")
        ax2.set_ylabel("Cumulative Return")
        ax2.grid(True, alpha=0.3)
        st.pyplot(fig2)

    except Exception as plot_err:
        st.warning(f"Plot/metrics failed: {str(plot_err)} (possibly too few data rows)")

    # Forecast next day
    try:
        latest_features = scaler_X.transform(features.iloc[-30:])[None]
        latest_tensor = torch.tensor(latest_features, dtype=torch.float32)
        with torch.no_grad():
            pred_scaled = model(latest_tensor).numpy()
        pred_returns = scaler_y.inverse_transform(pred_scaled)[0]

        # Use available columns (in case some ETFs missing)
        avail_etfs = targets.columns.tolist()
        cov = df[avail_etfs].pct_change().tail(252).cov().values if len(avail_etfs) > 0 else np.eye(len(avail_etfs)) * 0.01

        prev_w = np.array([0.0] * len(avail_etfs))
        weights, actions = optimize_portfolio(pred_returns, prev_w, cov)

        next_day = get_next_trading_day(datetime.now().date())

        st.subheader(f"Allocation & Signals for Next Trading Day: {next_day}")

        alloc_df = pd.DataFrame({
            'ETF': avail_etfs,
            'Predicted Return': pred_returns,
            'Weight': weights,
            'Action': actions
        }).round(4)

        st.table(alloc_df)

        fig_pie, ax_pie = plt.subplots()
        ax_pie.pie(weights, labels=avail_etfs, autopct='%1.1f%%', startangle=90)
        ax_pie.axis('equal')
        ax_pie.set_title("Recommended Portfolio Allocation")
        st.pyplot(fig_pie)

    except Exception as forecast_err:
        st.error(f"Forecast failed: {str(forecast_err)}")

st.info("Disclaimer: This is experimental/educational. Not financial advice. Past performance ≠ future results.")
st.info("If data fetch is stuck → check logs for Alpha Vantage / yfinance messages. Reboot app or wait for quota reset.")
