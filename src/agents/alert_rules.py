"""Fixed hazard rules for the Alert Agent (no LLM involved).

The Alert Agent decides *whether* there is a hazard purely from these rules, so
alerts are deterministic and testable. The LLM is only used afterwards to word
the messages for three audiences; `template_messages()` is the fallback wording
used when the LLM is unavailable or returns something unusable.

Thresholds follow common public conventions (US AQI categories, WHO UV bands,
NWS heat-index bands, Beaufort wind scale, AMS rain-rate classes) adjusted for
Karachi. They are all in `HOURLY_RULES` / `TOTAL_RULES` so they are easy to tune.

Each rule returns the HIGHEST severity reached in the 24-hour forecast:
    level 1 = Advisory, 2 = Warning, 3 = Danger
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.agents import config

LEVEL_NAMES = {1: "Advisory", 2: "Warning", 3: "Danger"}

# rule_id, metric column, title, direction, [(level, threshold), ...], unit
HOURLY_RULES = [
    ("aqi_high", "aqi", "Poor air quality", "high", [(1, 101), (2, 151), (3, 201)], "AQI"),
    ("heat_high", "temperature", "Extreme heat", "high", [(1, 38), (2, 42), (3, 45)], "°C"),
    ("cold_low", "temperature", "Unusually cold weather", "low", [(1, 8), (2, 4)], "°C"),
    ("heat_index_high", "heat_index", "Dangerous heat index", "high", [(1, 38), (2, 41), (3, 54)], "°C"),
    ("rain_rate_high", "precipitation", "Heavy rainfall", "high", [(1, 7.6), (2, 15), (3, 30)], "mm/h"),
    ("rain_likely", "rain_probability", "Rain likely", "high", [(1, 70)], "%"),
    ("humidity_high", "humidity", "Very humid air", "high", [(1, 90)], "%"),
    ("humidity_low", "humidity", "Very dry air", "low", [(1, 20)], "%"),
    ("uv_high", "uv_index", "High UV radiation", "high", [(1, 6), (2, 8), (3, 11)], ""),
    ("wind_high", "wind_speed", "Strong winds", "high", [(1, 40), (2, 62), (3, 89)], "km/h"),
]
# 24-hour accumulation rules: rule_id, metric, title, [(level, threshold)], unit
TOTAL_RULES = [
    ("rain_total_24h", "precipitation", "Heavy rainfall total (flood risk)", [(1, 25), (2, 50), (3, 100)], "mm / 24 h"),
]
WIND_SHIFT_DEGREES = 90.0
WIND_SHIFT_MIN_SPEED = 30.0

