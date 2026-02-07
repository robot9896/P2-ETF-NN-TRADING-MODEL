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
    'USD_Index': 'DX-Y.NYB',
    'Commodities': 'DBC',
    'Short_Rate': '^IRX',
    # Rolling vols computed from ETFs
}

ALL_TICKERS = ETFS + list(FACTORS.values())

def is_trading_day(date: datetime.date) -> bool:
    # Simple heuristic: skip weekends + common US holidays (expand as needed)
    if date.weekday() >= 5:
        return False
    # Major holidays approx (not exhaustive)
    holidays = [
        (date.month, date.day) in [(1,1), (7,4), (12,25), (1,20), (2,17), (5,26), (11,28)]
        for date in [date]  # placeholder
    ]
    return not any(holidays)

def get_next_trading_day(from_date: datetime.date) -> datetime.date:
    next_day = from_date + timedelta(days=1)
    while not is_trading_day(next_day):
        next_day += timedelta(days=1)
    return next_day

def fetch_data(start='2014-01-01', end=None):
    if end is None:
        end = datetime.now().strftime('%Y-%m-%d')
    df = yf.download(ALL_TICKERS, start=start, end=end, progress=False, auto_adjust=True)['Close']
    df = df.ffill()  # forward fill non-trading days
    return df

def prepare_features(df: pd.DataFrame, lookback=30):
    # Compute returns
    returns = df.pct_change().fillna(0)
    
    # Rolling 30-day volatility for SLV and VNQ (lagged)
    vol_slv = returns['SLV'].rolling(30).std().shift(1).fillna(0)
    vol_vnq = returns['VNQ'].rolling(30).std().shift(1).fillna(0)
    
    # Features: factors + lagged ETF returns + vols
    features = pd.concat([
        df[FACTORS.values()],           # factor levels
        returns[ETFS].shift(1),         # lagged ETF returns
        vol_slv.rename('SLV_Vol'),
        vol_vnq.rename('VNQ_Vol')
    ], axis=1).dropna()
    
    # Targets: next day ETF returns
    targets = returns[ETFS].loc[features.index]
    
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
