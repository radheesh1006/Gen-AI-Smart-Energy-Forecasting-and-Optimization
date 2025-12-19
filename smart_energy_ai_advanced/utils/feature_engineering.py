
import pandas as pd
import numpy as np


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df['date'] = pd.to_datetime(df['date'])
    df['hour'] = df['date'].dt.hour
    df['dayofweek'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    return df


def create_sliding_windows(values: np.ndarray, window: int, horizon: int):
    X, y = [], []
    for i in range(len(values) - window - horizon + 1):
        X.append(values[i:i+window])
        y.append(values[i+window:i+window+horizon])
    return np.array(X), np.array(y)
