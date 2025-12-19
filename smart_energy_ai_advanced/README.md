
# Smart Energy Forecasting and Optimization through Generative AI

An end-to-end, production-ready reference implementation for forecasting energy demand and generating optimization strategies using Generative AI.

## Features
- Synthetic & real data support (energy usage, weather, pricing).
- LSTM time-series forecasting with sliding window, normalization, and train/val/test splits.
- Recommendation Engine that turns forecasts + constraints into actionable strategies.
  - Uses OpenAI GPT when `OPENAI_API_KEY` is set, otherwise falls back to rule-based generation.
- Streamlit Dashboard for interactive visualization and exporting reports.
- Chatbot (FastAPI + optional OpenAI) for natural-language queries.
- Dockerized deployment with docker-compose.

## Project Structure
```
smart_energy_ai_advanced/
├── data/
│   ├── data_pipeline.py
│   └── sample_config.yaml
├── models/
│   ├── forecast_lstm.py
│   ├── evaluate.py
│   └── saved_model/
├── utils/
│   ├── feature_engineering.py
│   ├── gen_ai_recommendations.py
│   └── pricing.py
├── dashboard/
│   └── app.py
├── chatbot/
│   └── bot_api.py
├── deployment/
│   ├── Dockerfile
│   └── docker-compose.yml
├── .env.example
├── requirements.txt
└── README.md
```

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python data/data_pipeline.py --days 1095 --save data/energy_weather_price.csv
python models/forecast_lstm.py --data data/energy_weather_price.csv --save models/saved_model
python models/evaluate.py --data data/energy_weather_price.csv --model models/saved_model/model.keras
streamlit run dashboard/app.py
uvicorn chatbot.bot_api:app --host 0.0.0.0 --port 8000
```

## Environment Variables
Create `.env` (copy `.env.example`):
```
OPENAI_API_KEY=your_key_here
MODEL_PATH=models/saved_model/model.keras
DATA_PATH=data/energy_weather_price.csv
```

## Docker
```bash
docker compose up --build
```

## Outputs
- Trained Keras model saved to `models/saved_model/model.keras`
- Metrics (RMSE, MAE, MAPE) printed and saved to `models/saved_model/metrics.json`
- Recommendations shown in dashboard and accessible via API

## License
MIT
