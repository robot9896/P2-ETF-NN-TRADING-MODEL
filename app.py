import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import torch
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
        st.error("yfinance returned EMPTY DataFrame. Likely temporary Yahoo Finance issue, rate limit on Streamlit Cloud, or yfinance/Yahoo scraper broken today. Try rebooting the app later or switching data source.")
    elif not any(etf in df.columns for etf in ['TLT', 'GLD', 'SLV', 'TBT', 'VNQ']):
        st.warning("No ETF columns found (TLT/GLD/SLV/TBT/VNQ missing). Partial or failed download. Check logs for more.")
    else:
        st.info("Some data downloaded successfully.")

except Exception as e:
    st.error(f"Error during load/retrain: {str(e)}")
    st.info("Common causes: yfinance data fetch failed (Yahoo side), no valid rows after cleaning, or scaler issue on empty/NaN data.")

# If we got past the load, continue with plots and forecast (only if df not empty)
if 'df' in locals() and not df.empty:
    # Plot predicted vs actual on validation portion (~last 20%)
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

        fig, ax = plt.subplots(figsize=(10,6))
        for etf in targets.columns:
            ax.plot(targets.index[val_start+30:], preds_df[etf], label=f"Pred {etf}")
            ax.plot(targets.index[val_start+30:], y_val_true[etf].iloc[30:], label=f"Actual {etf}", linestyle='--')
        ax.legend()
        ax.set_title("Predicted vs Actual Returns (Validation Period)")
        st.pyplot(fig)
    except Exception as plot_err:
        st.warning(f"Plot failed (possibly due to few data rows): {str(plot_err)}")

    # Forecast next day
    try:
        latest_features = scaler_X.transform(features.iloc[-30:])[None]
        latest_tensor = torch.tensor(latest_features, dtype=torch.float32)
        with torch.no_grad():
            pred_scaled = model(latest_tensor).numpy()
        pred_returns = scaler_y.inverse_transform(pred_scaled)[0]

        cov = df[targets.columns].pct_change().tail(252).cov().values if len(targets.columns) > 0 else np.eye(5) * 0.01

        prev_w = np.array([0.0] * len(targets.columns))
        weights, actions = optimize_portfolio(pred_returns, prev_w, cov)

        next_day = get_next_trading_day(datetime.now().date())

        st.subheader(f"Allocation & Signals for Next Trading Day: {next_day}")

        alloc_df = pd.DataFrame({
            'ETF': targets.columns,
            'Predicted Return': pred_returns,
            'Weight': weights,
            'Action': actions
        }).round(4)

        st.table(alloc_df)

        fig_pie, ax_pie = plt.subplots()
        ax_pie.pie(weights, labels=targets.columns, autopct='%1.1f%%')
        ax_pie.set_title("Recommended Portfolio")
        st.pyplot(fig_pie)
    except Exception as forecast_err:
        st.error(f"Forecast failed: {str(forecast_err)}")

st.info("Disclaimer: This is experimental/educational. Not financial advice. Past performance ≠ future results.")
st.info("If stuck on data fetch → yfinance often has temporary Yahoo Finance issues on cloud hosts. Reboot app or try later.")
