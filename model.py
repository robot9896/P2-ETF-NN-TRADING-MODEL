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
                torch.tensor(self.y[idx+self_seq_len], dtype=torch.float32))

class ETF_GRU(nn.Module):
    def __init__(self, input_size, hidden_size=96, num_layers=2, dropout=0.15, output_size=5):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        _, h_n = self.gru(x)
        return self.fc(h_n[-1])

def train_gru(features, targets, seq_len=30, epochs=80, batch_size=32):
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    X_scaled = scaler_X.fit_transform(features)
    y_scaled = scaler_y.fit_transform(targets)

    dataset = TimeSeriesDataset(X_scaled, y_scaled, seq_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    input_size = features.shape[1]
    output_size = targets.shape[1]
    model = ETF_GRU(input_size, hidden_size=96, num_layers=2, dropout=0.15, output_size=output_size)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.0008)
    mse_loss = nn.MSELoss()
    bce_loss = nn.BCEWithLogitsLoss()

    model.train()
    for epoch in range(epochs):
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            out = model(X_batch)
            mse = mse_loss(out, y_batch)
            # Direction loss: BCE on sign
            out_sign = torch.sigmoid(out)  # probability >0
            y_sign = (y_batch > 0).float()
            bce = bce_loss(out, y_sign)
            loss = 0.7 * mse + 0.3 * bce  # weighted
            loss.backward()
            optimizer.step()

    torch.save(model.state_dict(), 'etf_gru.pth')
    torch.save({'scaler_X': scaler_X, 'scaler_y': scaler_y}, 'scalers.pth')
    return model, scaler_X, scaler_y

# ... (keep train_xgboost and predict_ensemble as before, no change)

# In load_or_retrain, call train_gru instead of train_model
def load_or_retrain(force_retrain=False):
    # ... (same as before, but call train_gru and train_xgboost)
    gru_model, scaler_X, scaler_y = train_gru(features, targets)
    # ...
