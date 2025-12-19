
FROM python:3.11-slim
WORKDIR /app

RUN apt-get update && apt-get install -y build-essential && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV DATA_PATH=data/energy_weather_price.csv
ENV MODEL_PATH=models/saved_model/model.keras

EXPOSE 8501 8000

CMD ["bash", "-lc", "streamlit run dashboard/app.py & uvicorn chatbot.bot_api:app --host 0.0.0.0 --port 8000"]
