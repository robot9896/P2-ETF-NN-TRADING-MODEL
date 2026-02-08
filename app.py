# Forecast next day
try:
    latest_features = features.iloc[-30:][None]
    latest_tensor = torch.tensor(scaler_X.transform(latest_features), dtype=torch.float32)
    with torch.no_grad():
        pred_scaled = gru_model(latest_tensor).numpy()
    final_pred = scaler_y.inverse_transform(pred_scaled)[0]

    cov = df[targets.columns].pct_change().tail(252).cov().values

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
    ax_pie.pie(weights, labels=targets.columns, autopct='%1.1f%%')
    ax_pie.set_title("Recommended Portfolio")
    st.pyplot(fig_pie)

except Exception as forecast_err:
    st.error(f"Forecast failed: {str(forecast_err)}")
