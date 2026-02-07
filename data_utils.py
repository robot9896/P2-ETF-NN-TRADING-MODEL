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
    'USD_Index': 'DX=F',           # Changed to more reliable ticker
    'Commodities': 'DBC',
    'Short_Rate': '^IRX',
    # Rolling vols are computed separately below
}

ALL_TICKERS = ETFS + list(FACTORS.values())


def is_trading_day(date: datetime.date) -> bool:
    """Simple heuristic: skip weekends + major US holidays (not exhaustive)"""
    if date.weekday() >= 5:  # Saturday or Sunday
        return False
    # Common US market holidays (month, day) - approximate
    holidays = [
        (1, 1),   # New Year's
        (1, 20),  # MLK (varies)
        (2, 17),  # Presidents' Day
        (5, 26),  # Memorial Day
        (7, 4),   # Independence Day
        (11, 28), # Thanksgiving
        (12, 25), # Christmas
    ]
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
    
    # Prefer Adj Close if available, fall back to Close
    if 'Adj Close' in df.columns.levels[0]:
        df = df['Adj Close']
    else:
        df = df['Close']
    
    # Forward fill missing values (non-trading days)
    df = df.ffill()
    
    # Drop any columns that are completely empty
    df = df.dropna(axis=1, how='all')
    
    print(f"Downloaded data shape: {df.shape}")
    return df


def prepare_features(df: pd.DataFrame, lookback=30):
    # Ensure we have all expected ETF columns
    missing_etfs = [e for e in ETFS if e not in df.columns]
    if missing_etfs:
        print(f"Warning: Missing ETF columns: {missing_etfs}")
    
    # Compute daily returns
    returns = df.pct_change().fillna(0)
    
    # Rolling volatility (lower min_periods to avoid too many NaNs early)
    vol_slv = returns['SLV'].rolling(30, min_periods=10).std().shift(1).fillna(0)
    vol_vnq = returns['VNQ'].rolling(30, min_periods=10).std().shift(1).fillna(0)
    
    # Only use factors that actually exist in the data
    available_factors = [col for col in FACTORS.values() if col in df.columns]
    if len(available_factors) < len(FACTORS):
        print(f"Warning: Only {len(available_factors)}/{len(FACTORS)} factors available")
    
    # Build feature set
    feature_parts = [
        df[available_factors],                  # factor levels
        returns[ETFS].shift(1),                 # lagged ETF returns
    ]
    
    if 'SLV' in returns.columns:
        feature_parts.append(vol_slv.rename('SLV_Vol'))
    if 'VNQ' in returns.columns:
        feature_parts.append(vol_vnq.rename('VNQ_Vol'))
    
    features = pd.concat(feature_parts, axis=1)
    
    # Final cleaning
    features = features.fillna(0)  # safe fallback for model
    
    # Align targets with features index
    targets = returns[ETFS].reindex(features.index)
    
    # Remove any rows where targets are still NaN (safety)
    valid_mask = targets.notna().all(axis=1)
    features = features[valid_mask]
    targets = targets[valid_mask]
    
    # Safety check
    if len(features) < 100:
        raise ValueError(
            f"Too few valid rows after data cleaning: {len(features)}. "
            "Check if data download succeeded and tickers are valid."
        )
    
    print(f"Prepared features shape: {features.shape}, targets shape: {targets.shape}")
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
