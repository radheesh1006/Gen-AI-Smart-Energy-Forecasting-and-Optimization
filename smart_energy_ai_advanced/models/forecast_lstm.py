
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping

from utils.feature_engineering import add_time_features


def prepare_sequences(df: pd.DataFrame, window: int = 48, horizon: int = 24):
    scaler = MinMaxScaler()
    feature_cols = ['energy_usage', 'temperature', 'humidity', 'solar_irradiance']
    values = scaler.fit_transform(df[feature_cols].values)

    X, y = [], []
    for i in range(len(values) - window - horizon):
        X.append(values[i:i+window, :])
        y.append(values[i+window:i+window+horizon, 0])
    X = np.array(X)
    y = np.array(y)
    return X, y, scaler


def train(data_path: str, save_dir: str, window: int = 48, horizon: int = 24):
    os.makedirs(save_dir, exist_ok=True)
    df = pd.read_csv(data_path)
    df = add_time_features(df)

    X, y, scaler = prepare_sequences(df, window=window, horizon=horizon)

    n = len(X)
    n_train = int(n*0.7)
    n_val = int(n*0.15)
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:n_train+n_val], y[n_train:n_train+n_val]
    X_test, y_test = X[n_train+n_val:], y[n_train+n_val:]

    model = Sequential([
        LSTM(64, input_shape=(X.shape[1], X.shape[2]), return_sequences=True),
        LSTM(32),
        Dense(horizon)
    ])
    model.compile(optimizer='adam', loss='mse')

    es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=50, batch_size=64, callbacks=[es], verbose=1)

    preds = model.predict(X_test)
    rmse = float(np.sqrt(np.mean((preds - y_test)**2)))
    mae = float(np.mean(np.abs(preds - y_test)))
    mape = float(np.mean(np.abs((y_test - preds) / np.clip(y_test, 1e-3, None))))

    metrics = {"rmse": rmse, "mae": mae, "mape": mape, "window": window, "horizon": horizon}
    with open(os.path.join(save_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    model_path = os.path.join(save_dir, 'model.keras')
    model.save(model_path)

    import joblib
    joblib.dump(scaler, os.path.join(save_dir, 'scaler.pkl'))

    print("Saved model to", model_path)
    print("Metrics:", metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/energy_weather_price.csv')
    parser.add_argument('--save', type=str, default='models/saved_model')
    parser.add_argument('--window', type=int, default=48)
    parser.add_argument('--horizon', type=int, default=24)
    args = parser.parse_args()
    train(args.data, args.save, args.window, args.horizon)
