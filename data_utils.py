import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import os
import time

ETFS = ['TLT', 'GLD', 'SLV', 'TBT', 'VNQ']

FACTORS = {
    '10Y_Yield': '^TNX',
    'Inflation_Proxy': 'TIP',
    'SP500': '^GSPC',
    'VIX': '^VIX',
    'USD_Index': 'DX=F',           # more reliable than DX-Y.NYB in many periods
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

    print(f"Fetching data from {start} to {end} for {len(ALL_TICKERS)} tickers...")

    for attempt in range(4):  # 4 attempts total
        try:
            df = yf.download(
                ALL_TICKERS,
                start=start,
                end=end,
                progress=False,
                auto_adjust=True,
                threads=True,
                timeout=30
            )

            # Handle multi-index columns
            if isinstance(df.columns, pd.MultiIndex):
                if 'Adj Close' in df.columns.levels[0]:
                    df = df['Adj Close']
                elif 'Close' in df.columns.levels[0]:
                    df = df['Close']
                else:
                    print("No Adj Close or Close level found → retrying")
                    time.sleep(4)
                    continue
            # else: already flat

            df = df.ffill().bfill().dropna(axis=1, how='all')

            available = df.columns.tolist()
            print(f"Attempt {attempt+1}: Downloaded {len(available)} columns: {available}")
            print(f"Shape: {df.shape}")

            etf_found = any(e in available for e in ETFS)
            if etf_found:
                missing = [t for t in ALL_TICKERS if t not in available]
                if missing:
                    print(f"Partial success. Missing tickers: {missing}")
                return df
            else:
                print("No ETF tickers found in this attempt.")

        except Exception as e:
            print(f"Download attempt {attempt+1} failed: {str(e)}")

        time.sleep(5 + attempt * 2)  # increasing backoff

    print("All download attempts failed. Returning empty DataFrame.")
    return pd.DataFrame(index=pd.date_range(start, end, freq='D'))


def prepare_features(df: pd.DataFrame, lookback=30):
    # Filter to only existing columns
    available_etfs = [e for e in ETFS if e in df.columns]
    if len(available_etfs) == 0:
        raise ValueError("No ETF data available after download. Cannot continue.")

    available_factors = [col for col in FACTORS.values() if col in df.columns]

    print(f"Available ETFs: {available_etfs}")
    print(f"Available factors: {available_factors}")

    returns = df.pct_change().fillna(0)

    # Rolling vols — default to zero series if ticker missing
    vol_slv = pd.Series(0.0, index=returns.index, name='SLV_Vol')
    vol_vnq = pd.Series(0.0, index=returns.index, name='VNQ_Vol')

    if 'SLV' in returns.columns:
        vol_slv = returns['SLV'].rolling(30, min_periods=10).std().shift(1).fillna(0)
    if 'VNQ' in returns.columns:
        vol_vnq = returns['VNQ'].rolling(30, min_periods=10).std().shift(1).fillna(0)

    # Build feature set
    feature_parts = []
    if available_factors:
        feature_parts.append(df[available_factors])
    if available_etfs:
        feature_parts.append(returns[available_etfs].shift(1))

    feature_parts.extend([vol_slv, vol_vnq])

    features = pd.concat(feature_parts, axis=1).fillna(0)

    # Targets (only available ETFs)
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
