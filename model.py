import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from data_utils import prepare_features, fetch_data, get_last_train_date, update_last_train_date
from datetime import datetime, timedelta
from xgboost import XGBRegressor

class TimeSeriesDataset(Dataset):
    def __init__(self, X, y, seq_len=30):
        self.X = X
        self.y = y
        self.seq_len = seq_len

    def __len__(self):
        return len(self.X) - self.seq_len

    def __getitem__(self, idx):
        return (torch.tensor(self.X[idx:idx+self.seq_len], dtype=torch.float32),
                torch.tensor(self.y[idx+self.seq_len], dtype=torch.float32))

class ETF_GRU(nn.Module):
    def __init__(self, input_size, hidden_size=96, num_layers=2, output_size=5, dropout=0.15):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        _, h_n = self.gru(x)
        return self.fc(h_n[-1])

def train_gru(features, targets, seq_len=30, hidden_size=96, num_layers=2, dropout=0.15, lr=0.0008, epochs=50, batch_size=32):
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    X_scaled = scaler_X.fit_transform(features)
    y_scaled = scaler_y.fit_transform(targets)

    dataset = TimeSeriesDataset(X_scaled, y_scaled, seq_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    input_size = features.shape[1]
    output_size = targets.shape[1]
    model = ETF_GRU(input_size, hidden_size, num_layers, output_size, dropout)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            out = model(X_batch)
            loss = criterion(out, y_batch)
            loss.backward()
            optimizer.step()

    torch.save(model.state_dict(), 'etf_gru.pth')
    torch.save({'scaler_X': scaler_X, 'scaler_y': scaler_y}, 'scalers.pth')
    return model, scaler_X, scaler_y

def train_xgboost(features, targets):
    X = features.values
    y = targets.values
    models = []
    for i in range(y.shape[1]):
        model = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, random_state=42)
        model.fit(X, y[:, i])
        models.append(model)
    torch.save(models, 'xgb_models.pth')  # Save for loading
    return models

def predict_ensemble(gru_model, xgb_models, scaler_X, scaler_y, latest_features):
    # GRU prediction
    latest_scaled = scaler_X.transform(latest_features)
    latest_tensor = torch.tensor(latest_scaled[None], dtype=torch.float32)
    with torch.no_grad():
        gru_pred_scaled = gru_model(latest_tensor).numpy()
    gru_pred = scaler_y.inverse_transform(gru_pred_scaled)[0]

    # XGBoost prediction
    X_latest = latest_features.values
    xgb_pred = np.array([m.predict(X_latest)[0] for m in xgb_models])

    # Ensemble average
    final_pred = 0.5 * gru_pred + 0.5 * xgb_pred
    return final_pred

def load_or_retrain(force_retrain=False):
    today = datetime.now().date()
    last_train = get_last_train_date()

    df = fetch_data()
    features, targets = prepare_features(df)

    if force_retrain or last_train is None or (today - last_train).days >= 7:
        print("Retraining GRU and XGBoost...")
        gru_model, scaler_X, scaler_y = train_gru(features, targets)
        xgb_models = train_xgboost(features, targets)
        update_last_train_date(today)
    else:
        print("Loading models...")
        input_size = features.shape[1]
        output_size = targets.shape[1]
        gru_model = ETF_GRU(input_size, output_size=output_size)
        gru_model.load_state_dict(torch.load('etf_gru.pth'))
        scalers = torch.load('scalers.pth')
        scaler_X = scalers['scaler_X']
        scaler_y = scalers['scaler_y']
        xgb_models = torch.load('xgb_models.pth')  # Load XGBoost

    return gru_model, xgb_models, scaler_X, scaler_y, df, features, targets
