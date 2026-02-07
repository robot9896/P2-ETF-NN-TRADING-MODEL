import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from data_utils import prepare_features, fetch_data, get_last_train_date, update_last_train_date
from datetime import datetime, timedelta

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

class ETF_LSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, output_size=5):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return self.fc(h_n[-1])

def train_model(features, targets, seq_len=30, epochs=50, batch_size=32):
    if len(features) < 100:
        raise ValueError(f"Too few features rows: {len(features)}")

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    X_scaled = scaler_X.fit_transform(features)
    y_scaled = scaler_y.fit_transform(targets)

    dataset = TimeSeriesDataset(X_scaled, y_scaled, seq_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    input_size = features.shape[1]  # dynamic based on current features
    model = ETF_LSTM(input_size=input_size, output_size=targets.shape[1])

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            out = model(X_batch)
            loss = criterion(out, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss / len(loader):.6f}")

    torch.save(model.state_dict(), 'etf_lstm.pth')
    torch.save({'scaler_X': scaler_X, 'scaler_y': scaler_y}, 'scalers.pth')
    print(f"Model saved with input_size = {input_size}")
    return model, scaler_X, scaler_y


def load_or_retrain(force_retrain=False):
    today = datetime.now().date()
    last_train = get_last_train_date()

    df = fetch_data()
    features, targets = prepare_features(df)

    current_input_size = features.shape[1]
    print(f"Current features shape: {features.shape} → expected input_size {current_input_size}")

    # Force retrain if:
    # - No last train date
    # - More than 7 days old
    # - OR force flag (e.g. after feature change)
    if force_retrain or last_train is None or (today - last_train).days >= 7:
        print("Retraining model (forced or scheduled)...")
        model, scaler_X, scaler_y = train_model(features, targets)
        update_last_train_date(today)
    else:
        print("Attempting to load existing model...")
        try:
            model = ETF_LSTM(input_size=current_input_size, output_size=targets.shape[1])
            model.load_state_dict(torch.load('etf_lstm.pth'))
            scalers = torch.load('scalers.pth')
            scaler_X = scalers['scaler_X']
            scaler_y = scalers['scaler_y']
            print("Model loaded successfully")
        except RuntimeError as e:
            if "size mismatch" in str(e):
                print(f"Size mismatch detected ({str(e)}). Forcing retrain.")
                model, scaler_X, scaler_y = train_model(features, targets)
                update_last_train_date(today)
            else:
                raise e

    return model, scaler_X, scaler_y, df, features, targets
