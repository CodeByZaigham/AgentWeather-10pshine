import json
import logging
import math
import os
from datetime import date, timedelta

import pandas as pd
import requests

from src.feature_store.hopsworks_client import get_feature_store


logger = logging.getLogger(__name__)

API_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

LATITUDE = 24.8607
LONGITUDE = 67.0011
TIMEZONE = "Asia/Karachi"

HOURLY_VARIABLES = [
     "temperature_2m",
     "relative_humidity_2m",
     "precipitation",
     "precipitation_probability",
     "uv_index",
     "wind_speed_10m",
     "wind_direction_10m",
]


def fetch_historical_weather(start_date, end_date):
     params = {
          "latitude": LATITUDE,
          "longitude": LONGITUDE,
          "start_date": start_date,
          "end_date": end_date,
          "hourly": ",".join(HOURLY_VARIABLES),
          "timezone": TIMEZONE,
          "temperature_unit": "celsius",
          "wind_speed_unit": "kmh",
          "precipitation_unit": "mm",
     }

     response = requests.get(API_URL, params=params, timeout=120)
     response.raise_for_status()

     data = response.json()

     if "hourly" not in data:
          raise ValueError(f"Unexpected API response: {data}")

     hourly = data["hourly"]

     df = pd.DataFrame({
          "time": hourly["time"],
          "temperature": hourly["temperature_2m"],
          "humidity": hourly["relative_humidity_2m"],
          "precipitation": hourly["precipitation"],
          "precipitation_probability": hourly["precipitation_probability"],
          "uv_index": hourly["uv_index"],
          "wind_speed": hourly["wind_speed_10m"],
          "wind_direction": hourly["wind_direction_10m"],
     })

     return df


print(fetch_historical_weather("2022-11-24" , "2026-12-06"))

