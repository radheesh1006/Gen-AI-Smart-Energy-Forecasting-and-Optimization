
import argparse
import json
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model

from utils.feature_engineering import add_time_features


def evaluate(data_path: str, model_path: str, scaler_path: str, window: int = 48, horizon: int = 24):
    df = pd.read_csv(data_path)
    df = add_time_features(df)

    scaler = joblib.load(scaler_path)
    feature_cols = ['energy_usage', 'temperature', 'humidity', 'solar_irradiance']
    values = scaler.transform(df[feature_cols].values)

    X, y = [], []
    for i in range(len(values) - window - horizon):
        X.append(values[i:i+window, :])
        y.append(values[i+window:i+window+horizon])
    X = np.array(X)
    y = np.array(y)

    model = load_model(model_path)
    preds = model.predict(X)

    true = y[:, :, 0]
    rmse = float(np.sqrt(np.mean((preds - true)**2)))
    mae = float(np.mean(np.abs(preds - true)))
    mape = float(np.mean(np.abs((true - preds) / np.clip(true, 1e-3, None))))

    results = {"rmse": rmse, "mae": mae, "mape": mape}
    print(json.dumps(results, indent=2))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/energy_weather_price.csv')
    parser.add_argument('--model', type=str, default='models/saved_model/model.keras')
    parser.add_argument('--scaler', type=str, default='models/saved_model/scaler.pkl')
    parser.add_argument('--window', type=int, default=48)
    parser.add_argument('--horizon', type=int, default=24)
    args = parser.parse_args()
    evaluate(args.data, args.model, args.scaler, args.window, args.horizon)
