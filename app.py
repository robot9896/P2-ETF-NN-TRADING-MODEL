# ... (keep top imports)

# After the daily/cumulative plots

# Year-wise annual returns chart
st.subheader("Year-Wise Predicted vs Actual Annual Returns (Validation Period)")

val_index = targets.index[val_start+30:]
val_years = np.unique(val_index.year)  # e.g. 2024, 2025

annual_pred = preds_df.groupby(preds_df.index.year).sum()
annual_actual = y_val_true.iloc[30:].groupby(y_val_true.index.year).sum()

fig_annual, ax_annual = plt.subplots(figsize=(10,6))
width = 0.35
x = np.arange(len(val_years))

for i, etf in enumerate(targets.columns):
    ax_annual.bar(x + i*width / 5, annual_pred[etf], width / 5, label=f"Pred {etf}")
    ax_annual.bar(x + i*width / 5 + width / 5, annual_actual[etf], width / 5, label=f"Actual {etf}", hatch='//')

ax_annual.set_xticks(x + width/2)
ax_annual.set_xticklabels(val_years)
ax_annual.set_title("Annual Returns Predicted vs Actual")
ax_annual.set_ylabel("Annual Return")
ax_annual.legend()
st.pyplot(fig_annual)

# ... (rest of app.py, forecast uses final_pred from ensemble)
