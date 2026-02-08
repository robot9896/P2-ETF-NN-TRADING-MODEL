import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import os
import time
from alpha_vantage.timeseries import TimeSeries

ETFS = ['TLT', 'GLD', 'SLV', 'TBT', 'VNQ']

FACTORS = {
    '10Y_Yield': '^TNX',
    'Inflation_Proxy': 'TIP',
    'SP500': '^GSPC',
    'VIX': '^VIX',
    'USD_Index': 'DX=F',
    'Commodities': 'DBC',
    'Short_Rate': '^IRX',
}

ALL_TICKERS = ETFS + list(FACTORS.values())

def is_trading_day(date: datetime.date) -> bool:
    if date.weekday() >= 5:
        return False
    holidays = [(1,1), (1,20), (2,17), (5,26), (7,4), (11,28), (12,25)]
    return (date.month, date.day) not in holidays

def get_next_trading_day(from_date: datetime.date) -> datetime.date:
    next_day = from_date + timedelta(days=1)
    while not is_trading_day(next_day):
        next_day += timedelta(days=1)
    return next_day

def fetch_data(start='2014-01-01', end=None):
    if end is None:
        end = datetime.now().strftime('%Y-%m-%d')

    api_key = os.environ.get('ALPHA_VANTAGE_KEY')
    if not api_key:
        raise ValueError("ALPHA_VANTAGE_KEY not found in Streamlit secrets.")

    print(f"Fetching data from {start} to {end} using Alpha Vantage...")
    ts = TimeSeries(key=api_key, output_format='pandas')

    all_data = {}
    for ticker in ALL_TICKERS:
        try:
            data, _ = ts.get_daily_adjusted(symbol=ticker, outputsize='full')
            if data.empty or '5. adjusted close' not in data.columns:
                print(f"No valid adjusted close for {ticker}")
                continue
            adj_close = data['5. adjusted close'].rename(ticker)
            adj_close.index = pd.to_datetime(adj_close.index)
            all_data[ticker] = adj_close
            print(f"Success: {ticker} - {len(adj_close)} rows")
            time.sleep(12.5)
        except Exception as e:
            print(f"Error {ticker}: {str(e)}")

    if not all_data:
        raise ValueError("No valid data from Alpha Vantage.")

    df = pd.DataFrame(all_data).sort_index()
    df = df.loc[start:end].ffill().bfill().dropna(axis=1, how='all')

    print(f"Final df shape: {df.shape}, columns: {df.columns.tolist()}")
    return df

def prepare_features(df: pd.DataFrame, lookback=30):
    available_etfs = [e for e in ETFS if e in df.columns]
    if len(available_etfs) == 0:
        raise ValueError("No ETF data available after download.")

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

    # Technical indicators: RSI (14) and MACD (12/26) for each ETF
    technical = []
    for etf in available_etfs:
        # RSI
        delta = df[etf].diff()
        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
        loss = -delta.where(delta < 0, 0).rolling(window=14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        rsi = rsi.shift(1).fillna(50)
        rsi.name = f'{etf}_RSI'
        technical.append(rsi)

        # MACD
        ema12 = df[etf].ewm(span=12, adjust=False).mean()
        ema26 = df[etf].ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        macd = macd.shift(1).fillna(0)
        macd.name = f'{etf}_MACD'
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
        raise ValueError(f"Too few valid rows: {len(features)}")

    print(f"Features shape: {features.shape} | Targets shape: {targets.shape}")
    return features, targets

def get_last_train_date():
    if os.path.exists('last_train.json'):
        with open('last_train.json', 'r') as f:
            data = json.load(f)
            return datetime.strptime(data['date'], '%Y-%m-%d').date()
    return None

def update_last_train_date(date: datetime.date):
    with open('last_train.json', 'w') as f:
        json.dump({'date': date.strftime('%Y-%m-%d')}, f)
