
import os
from typing import List, Dict
from dotenv import load_dotenv

load_dotenv()
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')


def rule_based_recommendations(pred_usage: List[float], temperatures: List[float], hours: List[int]) -> List[str]:
    recs = []
    avg_pred = sum(pred_usage) / len(pred_usage)
    hot_hours = [h for h, t in zip(hours, temperatures) if t >= 32]
    peak_hours = [h for h in hours if (10 <= h <= 16) or (19 <= h <= 22)]
    if hot_hours:
        recs.append(f"High temperature expected at hours {hot_hours}. Pre-cool facilities before peak to reduce HVAC load.")
    if peak_hours:
        recs.append(f"Shift non-critical loads away from peak tariff hours {peak_hours} to cut costs.")
    recs.append(f"Average predicted demand: {avg_pred:.1f} kWh. Schedule maintenance during off-peak (0-6h).")
    return recs


def generate_strategies(pred_usage: List[float], context: Dict[str, List[float]], hours: List[int]) -> List[str]:
    fallback = rule_based_recommendations(pred_usage, context.get('temperature', [30]*len(pred_usage)), hours)
    if not OPENAI_API_KEY:
        return fallback
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        system = "You are an energy optimization expert. Provide concise, actionable strategies with estimated savings and rationale."
        user = (
            "Objective: Reduce energy cost while maintaining operational constraints.
"
            f"Predicted usage (kWh): {pred_usage}
"
            f"Temperature (°C): {context.get('temperature')}
"
            f"Humidity: {context.get('humidity')}
"
            f"Solar: {context.get('solar')}
"
            f"Hours: {hours}"
        )
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.2
        )
        text = resp.choices[0].message.content
        return fallback + [text]
    except Exception:
        return fallback
