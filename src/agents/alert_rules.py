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

ADVICE = {  # rule_id -> (public, sensitive groups, outdoor workers)
    "aqi_high": (
        "Reduce long or intense outdoor activity and keep windows closed.",
        "Stay indoors, keep inhalers and medication within reach, and wear a well-fitted N95 mask if you must go out.",
        "Wear an N95/FFP2 respirator, shorten exposure and take breaks in cleaner indoor air.",
    ),
    "heat_high": (
        "Drink plenty of water and avoid the hottest hours of the afternoon.",
        "Elderly people, children and those with heart or kidney conditions should stay in cool places and check on each other.",
        "Schedule heavy work for early morning or evening, rest in shade every hour and drink water regularly.",
    ),
    "cold_low": (
        "Dress in warm layers, especially in the early morning.",
        "Keep elderly people, infants and those with respiratory illness warm and indoors.",
        "Wear insulating layers and gloves for early-morning shifts.",
    ),
    "heat_index_high": (
        "It will feel much hotter than the temperature shows; limit time in direct sun.",
        "Heat illness risk is high for the elderly, children and people with chronic illness; stay cool and hydrated.",
        "Take mandatory shade and water breaks; stop strenuous work at the peak of the heat.",
    ),
    "rain_rate_high": (
        "Expect waterlogged roads; avoid low-lying underpasses and drive slowly.",
        "Avoid unnecessary travel; people with limited mobility should plan for disruption.",
        "Secure equipment, avoid work near drains, excavations and exposed electrical lines.",
    ),
    "rain_likely": (
        "Carry an umbrella or rain jacket.",
        "Plan trips around the rain and allow extra time.",
        "Protect tools and materials from the rain and plan for slippery surfaces.",
    ),
    "humidity_high": (
        "The air will feel muggy; keep cool and hydrated.",
        "Humid air makes heat harder to tolerate for people with heart or breathing conditions.",
        "Sweat evaporates poorly in humid air; take more frequent cooling breaks.",
    ),
    "humidity_low": (
        "Very dry air; drink water and moisturise skin and lips.",
        "Dry air can aggravate asthma and eye irritation; keep medication nearby.",
        "Dust and dryness are likely; use eye protection and drink water regularly.",
    ),
    "uv_high": (
        "Use sunscreen, a hat and sunglasses between late morning and mid-afternoon.",
        "Children, and anyone with sensitive skin or eyes, should stay in shade around midday.",
        "Cover skin, wear a wide-brimmed hat and reapply sunscreen during outdoor shifts.",
    ),
    "wind_high": (
        "Secure loose objects and be careful with high-sided vehicles and bikes.",
        "Strong winds can lift dust and irritate airways; limit time outdoors if you have asthma.",
        "Avoid work at height and near cranes, scaffolding or hoardings; secure materials.",
    ),
    "wind_shift": (
        "Wind direction is expected to change sharply; conditions at the coast may change quickly.",
        "Sudden wind shifts can bring dust or humid sea air; keep medication handy.",
        "Check lifting and loading plans; gusts may change direction without warning.",
    ),
    "rain_total_24h": (
        "A lot of rain is expected today; avoid flood-prone streets and underpasses.",
        "Stay home if possible; flooding can cut off access to medical care and cause power outages.",
        "Pause work in low-lying or excavated areas and keep clear of flooded roads.",
    ),
}


