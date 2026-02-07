# ETF Neural Network Trading Model

LSTM-based daily forecast & constrained portfolio optimization for TLT, GLD, SLV, TBT, VNQ.

## Setup

1. `pip install -r requirements.txt`
2. `streamlit run app.py`

- Model retrains every 7 days automatically
- Uses yfinance (no key needed)
- Change factors/tickers in `data_utils.py`

## Deployment to Streamlit Cloud

1. Push to GitHub
2. Go to https://share.streamlit.io → New app → connect repo
3. Deploy

Enjoy!
