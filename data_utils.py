# ... (keep your current data_utils.py, but replace prepare_features with this)

def prepare_features(df: pd.DataFrame, lookback=30):
    available_etfs = [e for e in ETFS if e in df.columns]
    if len(available_etfs) == 0:
        raise ValueError("No ETF data available after download. Cannot continue.")

    available_factors = [col for col in FACTORS.values() if col in df.columns]

    print(f"Available ETFs: {available_etfs}")
    print(f"Available factors: {available_factors}")

    returns = df.pct_change().fillna(0)

    vol_slv = pd.Series(0.0, index=returns.index, name='SLV_Vol')
    vol_vnq = pd.Series(0.0, index=returns.index, name='VNQ_Vol')

    if 'SLV' in returns.columns:
        vol_slv = returns['SLV'].rolling(30, min_periods=10).std().shift(1).fillna(0)
    if 'VNQ' in returns.columns:
        vol_vnq = returns['VNQ'].rolling(30, min_periods=10).std().shift(1).fillna(0)

    # Add RSI and MACD for each ETF
    technical = []
    for etf in available_etfs:
        # RSI (14 day)
        delta = df[etf].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        rsi = rsi.shift(1).fillna(50)  # Neutral start
        rsi.rename(f'{etf}_RSI', inplace=True)
        technical.append(rsi)

        # MACD (12/26 EMA difference)
        ema12 = df[etf].ewm(span=12, adjust=False).mean()
        ema26 = df[etf].ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        macd = macd.shift(1).fillna(0)
        macd.rename(f'{etf}_MACD', inplace=True)
        technical.append(macd)

    feature_parts = []
    if available_factors:
        feature_parts.append(df[available_factors])
    if available_etfs:
        feature_parts.append(returns[available_etfs].shift(1))
    feature_parts.extend([vol_slv, vol_vnq])
    feature_parts.extend(technical)

    features = pd.concat(feature_parts, axis=1).fillna(0)

    targets = returns[available_etfs].reindex(features.index).fillna(0)

    valid_mask = targets.notna().all(axis=1)
    features = features[valid_mask]
    targets = targets[valid_mask]

    if len(features) < 100:
        raise ValueError(f"Too few valid rows after cleaning: {len(features)} rows")

    print(f"Features shape: {features.shape} | Targets shape: {targets.shape}")
    print(f"Features columns: {features.columns.tolist()}")
    return features, targets
