
import argparse
import numpy as np
import pandas as pd
import yaml


def generate_synthetic_data(days: int = 365*3, config_path: str = None) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    if config_path:
        with open(config_path, 'r') as f:
            cfg = yaml.safe_load(f)
    else:
        cfg = {
            'seasonality': {'annual_amplitude': 120, 'weekly_amplitude': 60},
            'weather': {'base_temp_c': 30, 'temp_noise': 3, 'humidity_base': 0.65, 'solar_irradiance_base': 600},
            'price': {'base_tariff': 6.0, 'peak_multiplier': 1.5, 'offpeak_multiplier': 0.7}
        }

    hours = days * 24
    dates = pd.date_range(end=pd.Timestamp.today().floor('H'), periods=hours, freq='H')
    t = np.arange(hours)
    annual = cfg['seasonality']['annual_amplitude'] * np.sin(2*np.pi*t/(24*365))
    weekly = cfg['seasonality']['weekly_amplitude'] * np.sin(2*np.pi*t/(24*7))

    base_temp = cfg['weather']['base_temp_c'] + 8*np.sin(2*np.pi*t/(24*365))
    temperature = base_temp + rng.normal(0, cfg['weather']['temp_noise'], size=hours)
    humidity = np.clip(cfg['weather']['humidity_base'] + 0.1*np.sin(2*np.pi*t/(24*7)) + rng.normal(0, 0.05, size=hours), 0.3, 0.95)
    solar = np.clip(cfg['weather']['solar_irradiance_base'] * np.maximum(0, np.sin(2*np.pi*(dates.hour-6)/24)), 0, None)

    base_usage = 450 + 0.3*annual + 0.2*weekly
    hvac_load = 6 * np.maximum(0, temperature - 28)
    process_load = 80 + 20*(dates.dayofweek < 5)
    lighting_load = 30 + 20*((dates.hour >= 19) | (dates.hour <= 6))
    noise = rng.normal(0, 20, size=hours)
    energy_usage = np.clip(base_usage + hvac_load + process_load + lighting_load + noise, 100, None)

    df = pd.DataFrame({
        'date': dates,
        'energy_usage': energy_usage,
        'temperature': temperature,
        'humidity': humidity,
        'solar_irradiance': solar,
    })
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--days', type=int, default=365*3)
    parser.add_argument('--config', type=str, default='data/sample_config.yaml')
    parser.add_argument('--save', type=str, default='data/energy_weather_price.csv')
    args = parser.parse_args()

    df = generate_synthetic_data(days=args.days, config_path=args.config)
    df.to_csv(args.save, index=False)
    print(f"Saved synthetic dataset to {args.save} with {len(df)} rows.")

if __name__ == '__main__':
    main()
