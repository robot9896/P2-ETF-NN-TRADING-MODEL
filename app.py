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

# Load or retrain models
gru_model, xgb_models, scaler_X, scaler_y, df, features, targets = load_or_retrain()

st.success(f"Model loaded/trained. Last data date: {df.index[-1].date() if not df.empty else 'No data'}")

# Debug section
st.subheader("Debug: Data Download Status")
st.write("Downloaded columns:", df.columns.tolist())
st.write("DataFrame shape:", df.shape)

if df.empty:
    st.error("No data was downloaded. Check API quota, key, or network.")
elif not any(etf in df.columns for etf in ['TLT', 'GLD', 'SLV', 'TBT', 'VNQ']):
    st.warning("No ETF columns found (TLT/GLD/SLV/TBT/VNQ missing). Partial download.")
else:
    st.info("Data downloaded successfully.")

# Validation predictions and metrics
if 'targets' in locals() and not targets.empty:
    try:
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

        # Metrics
        metrics = {}
        for etf in targets.columns:
            actual = y_val_true[etf].iloc[30:].values
            pred = preds_df[etf].values
            mae = np.mean(np.abs(pred - actual))
            dir_acc = np.mean(np.sign(pred) == np.sign(actual)) * 100 if len(pred) > 0 else np.nan
            corr = np.corrcoef(pred, actual)[0,1] if len(pred) > 1 else np.nan
            metrics[etf] = {'MAE': round(mae, 6), 'Dir Acc (%)': round(dir_acc, 2), 'Correlation': round(corr, 3)}

        st.subheader("Prediction Performance Metrics (Validation Period)")
        st.table(pd.DataFrame(metrics).T)

        # Daily returns plot
        fig_daily, ax_daily = plt.subplots(figsize=(12, 6))
        for etf in targets.columns:
            ax_daily.plot(targets.index[val_start+30:], preds_df[etf], label=f"Pred {etf}", alpha=0.7)
            ax_daily.plot(targets.index[val_start+30:], y_val_true[etf].iloc[30:], label=f"Actual {etf}", linestyle='--', alpha=0.7)
        ax_daily.legend()
        ax_daily.set_title("Predicted vs Actual Daily Returns (Validation Period)")
        ax_daily.set_ylabel("Daily Return")
        ax_daily.grid(True, alpha=0.3)
        st.pyplot(fig_daily)

        # Cumulative returns plot
        cum_pred = preds_df.cumsum()
        cum_actual = y_val_true.iloc[30:].cumsum()

        fig_cum, ax_cum = plt.subplots(figsize=(12, 6))
        for etf in targets.columns:
            ax_cum.plot(cum_pred.index, cum_pred[etf], label=f"Pred Cum {etf}")
            ax_cum.plot(cum_actual.index, cum_actual[etf], label=f"Actual Cum {etf}", linestyle='--')
        ax_cum.legend()
        ax_cum.set_title("Cumulative Predicted vs Actual Returns (Validation Period)")
        ax_cum.set_ylabel("Cumulative Return")
        ax_cum.grid(True, alpha=0.3)
        st.pyplot(fig_cum)

        # Year-wise annual returns bar chart
        st.subheader("Year-Wise Predicted vs Actual Annual Returns (Validation Period)")
        val_index = targets.index[val_start+30:]
        years = np.unique(val_index.year)

        annual_pred = preds_df.groupby(preds_df.index.year).sum()
        annual_actual = y_val_true.iloc[30:].groupby(y_val_true.index.year).sum()

        fig_yr, ax_yr = plt.subplots(figsize=(10, 6))
        width = 0.35
        x = np.arange(len(years))

        for i, etf in enumerate(targets.columns):
            ax_yr.bar(x + i * width / 5, annual_pred.get(etf, pd.Series(0, index=years)), width / 5, label=f"Pred {etf}")
            ax_yr.bar(x + i * width / 5 + width / 5, annual_actual.get(etf, pd.Series(0, index=years)), width / 5, label=f"Actual {etf}", hatch='//')

        ax_yr.set_xticks(x + width / 2)
        ax_yr.set_xticklabels(years)
        ax_yr.set_title("Annual Returns: Predicted vs Actual")
        ax_yr.set_ylabel("Annual Return")
        ax_yr.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax_yr.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_yr)

    except Exception as plot_err:
        st.warning(f"Plotting/metrics failed: {str(plot_err)} (possibly too few rows)")

# Forecast next day using ensemble
try:
    # Use last available row for prediction
    latest_features = features.iloc[-1:]  # shape (1, num_features)
    final_pred = predict_ensemble(gru_model, xgb_models, scaler_X, scaler_y, latest_features)

    cov = df[targets.columns].pct_change().tail(252).cov().values if len(targets.columns) > 0 else np.eye(len(final_pred)) * 0.01

    prev_w = np.array([0.0] * len(final_pred))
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
    ax_pie.pie(weights, labels=targets.columns, autopct='%1.1f%%', startangle=90)
    ax_pie.axis('equal')
    ax_pie.set_title("Recommended Portfolio Allocation")
    st.pyplot(fig_pie)

except Exception as forecast_err:
    st.error(f"Forecast failed: {str(forecast_err)}")

st.info("Disclaimer: This is experimental/educational. Not financial advice. Past performance ≠ future results.")
st.info("Data via Alpha Vantage / yfinance fallback. Model uses GRU + XGBoost ensemble.")
