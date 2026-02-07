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
    'USD_Index': 'DX=F',          # may fail — Alpha Vantage has spotty futures support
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
        raise ValueError("ALPHA_VANTAGE_KEY not found in Streamlit secrets. Add it in app settings.")

    print(f"Fetching data from {start} to {end} using Alpha Vantage...")
    ts = TimeSeries(key=api_key, output_format='pandas')

    all_data = {}
    for ticker in ALL_TICKERS:
        try:
            data, meta = ts.get_daily_adjusted(symbol=ticker, outputsize='full')
            if data.empty:
                print(f"No data returned for {ticker} (empty response)")
                continue
            if '5. adjusted close' not in data.columns:
                print(f"Adjusted close column missing for {ticker}. Columns: {data.columns.tolist()}")
                continue
            adj_close = data['5. adjusted close'].rename(ticker)
            adj_close.index = pd.to_datetime(adj_close.index)
            all_data[ticker] = adj_close
            print(f"Success: {ticker} - {len(adj_close)} rows")
        except Exception as e:
            print(f"Error downloading {ticker}: {str(e)}")
        time.sleep(12.5)  # Free tier: ~5 calls/min → 12 sec delay

    if not all_data:
        raise ValueError(
            "No valid data downloaded from Alpha Vantage. "
            "Check logs for per-ticker errors, API key/quota, "
            "or if symbols are supported (e.g. DX=F may not work)."
        )

    df = pd.DataFrame(all_data).sort_index()
    df = df.loc[start:end] if start <= df.index.max() else df
    df = df.ffill().bfill().dropna(axis=1, how='all')

    available = df.columns.tolist()
    print(f"Final df shape: {df.shape}, columns: {available}")
    missing = [t for t in ALL_TICKERS if t not in available]
    if missing:
        print(f"Missing tickers: {missing} - these will be skipped in features")

    return df


def prepare_features(df: pd.DataFrame, lookback=30):
    available_etfs = [e for e in ETFS if e in df.columns]
    if len(available_etfs) == 0:
        raise ValueError("No ETF data available after download. Check API key / limits / ticker support.")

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

    feature_parts = []
    if available_factors:
        feature_parts.append(df[available_factors])
    if available_etfs:
        feature_parts.append(returns[available_etfs].shift(1))

    feature_parts.extend([vol_slv, vol_vnq])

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


def get_last_train_date():
    if os.path.exists('last_train.json'):
        with open('last_train.json', 'r') as f:
            data = json.load(f)
            return datetime.strptime(data['date'], '%Y-%m-%d').date()
    return None


def update_last_train_date(date: datetime.date):
    with open('last_train.json', 'w') as f:
        json.dump({'date': date.strftime('%Y-%m-%d')}, f)
