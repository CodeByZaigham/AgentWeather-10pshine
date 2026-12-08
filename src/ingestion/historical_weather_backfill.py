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


# print(fetch_historical_weather("2022-11-24" , "2026-12-06"))

def prepare_weather_records(df):
    ingestion_time = pd.Timestamp.now(tz="UTC").tz_localize(None)

    # Convert Karachi local timestamps to timezone-naive UTC.
    timestamps = (
        pd.to_datetime(df["time"], utc=False)
        .dt.tz_localize(TIMEZONE)
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
    )

    records = []

    for index, row in df.iterrows():
        direction = row["wind_direction"]

        if pd.isna(direction):
            wind_sine = None
            wind_cosine = None
        else:
            radians = math.radians(float(direction))
            wind_sine = math.sin(radians)
            wind_cosine = math.cos(radians)

        raw_payload = {
            "source": "Open-Meteo Historical Forecast API",
            "city": "Karachi",
            "time": row["time"],
            "temperature": row["temperature"],
            "humidity": row["humidity"],
            "precipitation": row["precipitation"],
            "precipitation_probability": row["precipitation_probability"],
            "uv_index": row["uv_index"],
            "wind_speed": row["wind_speed"],
            "wind_direction": direction,
        }

        records.append({
            "city": "Karachi",
            "timestamp": timestamps.iloc[index],
            "ingestion_timestamp": ingestion_time,
            "temperature": row["temperature"],
            "humidity": row["humidity"],
            "precipitation": row["precipitation"],
            "precipitation_probability": row["precipitation_probability"],
            "uv_index": row["uv_index"],
            "wind_speed": row["wind_speed"],
            "wind_sine": wind_sine,
            "wind_cosine": wind_cosine,
            "raw_payload_json": json.dumps(
                raw_payload,
                default=str
            ),
        })

    return pd.DataFrame(records)

def upload_weather_backfill(df):
    if df.empty:
        logger.warning("No historical weather records to upload.")
        return

    fs = get_feature_store()

    feature_group = fs.get_feature_group(
        name="raw_weather_observations",
        version=1,
    )

    df["precipitation_probability"] = (
    pd.to_numeric(
        df["precipitation_probability"],
        errors="coerce"
    )
    .round()
    .astype("Int64")
)

    # Existing primary key: city + timestamp.
    # Upsert prevents duplicate observation timestamps.
    feature_group.insert(
        df,
        write_options={"wait_for_job": True},
    )

    logger.info(
        "Uploaded %s historical weather observations.",
        len(df),
    )

def backfill_weather(start_date, end_date):
    current_date = date.fromisoformat(start_date)
    final_date = date.fromisoformat(end_date)

    if current_date > final_date:
        raise ValueError("Start date must not be after end date.")

    total_rows = 0

    while current_date <= final_date:
        chunk_end = min(
            current_date + timedelta(days=29),
            final_date,
        )

        logger.info(
            "Fetching historical weather: %s to %s",
            current_date,
            chunk_end,
        )

        raw_df = fetch_historical_weather(
            current_date.isoformat(),
            chunk_end.isoformat(),
        )

        if raw_df.empty:
            logger.warning(
                "No records returned for %s to %s",
                current_date,
                chunk_end,
            )
        else:
            prepared_df = prepare_weather_records(raw_df)
            upload_weather_backfill(prepared_df)
            total_rows += len(prepared_df)

        current_date = chunk_end + timedelta(days=1)

    logger.info(
        "Weather backfill completed. Total rows processed: %s",
        total_rows,
    )

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    start = os.getenv(
        "BACKFILL_START_DATE",
        "2024-11-07",
    )

    # Avoid requesting today's incomplete historical data.
    end = os.getenv(
        "BACKFILL_END_DATE",
        (date.today() - timedelta(days=1)).isoformat(),
    )

    backfill_weather(start, end)