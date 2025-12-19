
import numpy as np


def dynamic_tariff(hour: int, base: float = 6.0, peak_multiplier: float = 1.5, offpeak_multiplier: float = 0.7) -> float:
    if (10 <= hour <= 16) or (19 <= hour <= 22):
        return base * peak_multiplier
    if 0 <= hour <= 6:
        return base * offpeak_multiplier
    return base


def cost_for_usage(usage_series, hours, base=6.0):
    return float(np.sum([u * dynamic_tariff(h, base=base) for u, h in zip(usage_series, hours)]))
