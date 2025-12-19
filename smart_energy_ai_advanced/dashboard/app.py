
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model

from utils.feature_engineering import add_time_features
from utils.gen_ai_recommendations import generate_strategies

st.set_page_config(page_title="Smart Energy AI", layout="wide")
st.title("Smart Energy Forecasting & Optimization")

DATA_PATH = os.getenv('DATA_PATH', 'data/energy_weather_price.csv')
MODEL_PATH = os.getenv('MODEL_PATH', 'models/saved_model/model.keras')
SCALER_PATH = 'models/saved_model/scaler.pkl'

@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    return add_time_features(df)

@st.cache_resource
def load_artifacts():
    model = load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

with st.sidebar:
    st.header("Settings")
    window = st.number_input("History window (hours)", min_value=24, max_value=168, value=48)
    horizon = st.number_input("Forecast horizon (hours)", min_value=6, max_value=72, value=24)

    st.caption("Upload a CSV with columns: date, energy_usage, temperature, humidity, solar_irradiance")
    uploaded = st.file_uploader("Upload data (optional)", type=['csv'])

if uploaded:
    df = pd.read_csv(uploaded)
    df = add_time_features(df)
else:
    df = load_data(DATA_PATH)

model, scaler = load_artifacts()
feature_cols = ['energy_usage', 'temperature', 'humidity', 'solar_irradiance']
values = scaler.transform(df[feature_cols].values)

if len(values) < window:
    st.error("Not enough data for the selected window.")
else:
    X = values[-window:, :][None, ...]
    preds = model.predict(X)[0]

    last_date = pd.to_datetime(df['date'].iloc[-1])
    future_index = pd.date_range(last_date + pd.Timedelta(hours=1), periods=horizon, freq='H')
    future_hours = [d.hour for d in future_index]

    last_temp = df['temperature'].iloc[-1]
    temps = list(np.clip(last_temp + np.linspace(0, 2, horizon), 20, 45))
    humidity = list(np.clip(df['humidity'].iloc[-1] + np.linspace(0, 0.02, horizon), 0.3, 0.95))
    solar = list(np.clip(df['solar_irradiance'].iloc[-1] * np.ones(horizon), 0, None))

    st.subheader("Forecast (next {} hours)".format(horizon))
    forecast_df = pd.DataFrame({
        'date': future_index,
        'pred_energy_usage': preds,
        'temperature': temps,
        'humidity': humidity,
        'solar_irradiance': solar
    })
    st.line_chart(forecast_df.set_index('date')[['pred_energy_usage']])

    st.subheader("Generative AI Recommendations")
    strategies = generate_strategies(preds.tolist(), {
        'temperature': temps,
        'humidity': humidity,
        'solar': solar
    }, future_hours)
    for s in strategies:
        st.write("- ", s)

    if st.button("Export Recommendations to CSV"):
        out = pd.DataFrame({'recommendation': strategies})
        out.to_csv('data/recommendations.csv', index=False)
        st.success("Saved to data/recommendations.csv")
