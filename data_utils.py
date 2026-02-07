import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import os

ETFS = ['TLT', 'GLD', 'SLV', 'TBT', 'VNQ']

FACTORS = {
    '10Y_Yield': '^TNX',
    'Inflation_Proxy': 'TIP',
    'SP500': '^GSPC',
    'VIX': '^VIX',
    'USD_Index': 'DX=F',           # Reliable alternative; fallback if fails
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
    print(f"Fetching data from {start} to {end}...")
    df = yf.download(ALL_TICKERS, start=start, end=end, progress=False, auto_adjust=True, threads=True)
    
    # Handle multi-index or single level
    if isinstance(df.columns, pd.MultiIndex):
        if 'Adj Close' in df.columns.levels[0]:
            df = df['Adj Close']
        else:
            df = df['Close']
    # else: already single level
    
    df = df.ffill().bfill()  # Fill edges too
    df = df.dropna(axis=1, how='all')  # Drop completely empty tickers
    
    print(f"Downloaded columns: {df.columns.tolist()}")
    print(f"Shape: {df.shape}")
    
    missing = [t for t in ALL_TICKERS if t not in df.columns]
    if missing:
        print(f"WARNING: Missing tickers (no data): {missing}")
    
    return df


def prepare_features(df: pd.DataFrame, lookback=30):
    # Only use tickers that actually exist
    available_etfs = [e for e in ETFS if e in df.columns]
    if len(available_etfs) < len(ETFS):
        print(f"WARNING: Only {len(available_etfs)}/{len(ETFS)} ETFs available: {available_etfs}")
    
    available_factors = [col for col in FACTORS.values() if col in df.columns]
    
    if not available_etfs:
        raise ValueError("No ETF data downloaded at all. Check internet/yfinance status.")
    
    returns = df.pct_change().fillna(0)
    
    # Rolling vols only for available ETFs
    vol_slv = pd.Series(0.0, index=returns.index, name='SLV_Vol')
    vol_vnq = pd.Series(0.0, index=returns.index, name='VNQ_Vol')
    
    if 'SLV' in returns.columns:
        vol_slv = returns['SLV'].rolling(30, min_periods=10).std().shift(1).fillna(0)
    if 'VNQ' in returns.columns:
        vol_vnq = returns['VNQ'].rolling(30, min_periods=10).std().shift(1).fillna(0)
    
    # Build features safely
    feature_parts = []
    if available_factors:
        feature_parts.append(df[available_factors])
    if available_etfs:
        feature_parts.append(returns[available_etfs].shift(1))
    feature_parts.extend([vol_slv, vol_vnq])
    
    features = pd.concat(feature_parts, axis=1).fillna(0)
    
    # Targets only for available ETFs (model will adapt if fewer)
    targets = returns[available_etfs].reindex(features.index).fillna(0)
    
    valid_mask = targets.notna().all(axis=1)
    features = features[valid_mask]
    targets = targets[valid_mask]
    
    if len(features) < 100:
        raise ValueError(f"Too few valid rows: {len(features)}. Likely data download issue.")
    
    print(f"Features shape: {features.shape} | Targets shape: {targets.shape}")
    print(f"Features columns: {features.columns.tolist()}")
    return features, targets


def get_last_train_date():
    if os.path.exists('last_train.json'):
        with open('last_train.json', 'r') as f:
            return datetime.strptime(json.load(f)['date'], '%Y-%m-%d').date()
    return None


def update_last_train_date(date: datetime.date):
    with open('last_train.json', 'w') as f:
        json.dump({'date': date.strftime('%Y-%m-%d')}, f)
