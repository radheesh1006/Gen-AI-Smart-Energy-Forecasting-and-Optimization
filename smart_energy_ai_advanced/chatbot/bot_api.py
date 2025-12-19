
from fastapi import FastAPI
from pydantic import BaseModel
from utils.gen_ai_recommendations import generate_strategies

app = FastAPI(title="Smart Energy Chatbot")

class Query(BaseModel):
    predicted_usage: list
    temperature: list
    humidity: list
    solar: list
    hours: list

@app.post('/optimize')
async def optimize(q: Query):
    strategies = generate_strategies(q.predicted_usage, {
        'temperature': q.temperature,
        'humidity': q.humidity,
        'solar': q.solar
    }, q.hours)
    return {"strategies": strategies}
