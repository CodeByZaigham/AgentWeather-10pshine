import logging
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
from src.ingestion.openmeteo_client import get_weather
from src.ingestion.aqicn_client import get_AQI
from src.feature_store.raw_feature_groups import (
    upload_weather,
    upload_aqi
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

WEATHER_FILE = RAW_DIR / "weather_observations.csv"
AQI_FILE = RAW_DIR / "aqi_station_observations.csv"


def append_to_csv(data, filepath):
    if not data:
        return

    df = pd.DataFrame(data)

    df.to_csv(
        filepath,
        mode="a",
        header=not filepath.exists(),
        index=False
    )


def save_weather(weather):
    now = datetime.now(timezone.utc).isoformat()

    timestamp = pd.Timestamp(weather["time"])

    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("Asia/Karachi")

    timestamp = timestamp.tz_convert("UTC")

    record = {
        "timestamp": timestamp.isoformat(),
        "ingestion_timestamp": now,
        "city": weather["city"],
        "temperature": weather["temperature"],
        "humidity": weather["humidity"],
        "precipitation": weather["precipitation"],
        "precipitation_probability": weather["precipitation_probability"],
        "uv_index": weather["uv_index"],
        "wind_speed": weather["wind_speed"],
        "wind_sine": weather["wind_sine"],
        "wind_cosine": weather["wind_cosine"]
    }

    append_to_csv([record], WEATHER_FILE)


def save_aqi(stations):
    now = datetime.now(timezone.utc).isoformat()

    records = []

    for station in stations:
        lat, lon = station["coordinates"]

        records.append({
            "timestamp": station["last_updated"],
            "ingestion_timestamp": now,
            "city": "Karachi",
            "station_id": station["station_id"],
            "station": station["station"],
            "aqi": station["aqi"],
            "dominant_pollutant": station["dominant_pollutant"],
            "pm25": station["pollutants"].get("pm25"),
            "pm10": station["pollutants"].get("pm10"),
            "latitude": lat,
            "longitude": lon
        })

    append_to_csv(records, AQI_FILE)

def run_ingestion():

    errors = []

    # Weather ingestion
    try:
        logger.info("Fetching Open-Meteo data...")

        weather = get_weather()

        upload_weather(weather)

        logger.info("Weather ingestion completed.")

    except Exception as e:
        logger.exception("Weather ingestion failed.")
        errors.append(e)

    # AQI ingestion
    try:
        logger.info("Fetching AQICN station data...")

        stations = get_AQI()

        upload_aqi(stations["stations"])

        logger.info(
            f"AQI ingestion completed: {len(stations)} stations."
        )

    except Exception as e:
        logger.exception("AQI ingestion failed.")
        errors.append(e)

    if errors:
        raise RuntimeError(
            f"Ingestion completed with {len(errors)} failure(s)."
        )


if __name__ == "__main__":
    run_ingestion()
