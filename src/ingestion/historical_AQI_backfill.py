# Skipping the AQICN historical backfill for now and continue collecting live AQICN data every hour because AQICN doesnt provide any historical
# API endpoint.

# AQICN allow organizations and developers to request historical data from their webpage. but the problem is there is only one station available
# for historical data. additionally the webpage explicitly mentions that they do not fullfil every request because of small team.

# MY DECISION:
# I would keep station-level raw data, and create a separate city-level AQI dataset during preprocessing.
# changing our existing live AQICN schema just to make it match with a Kaggle dataset would introduce problems.

# PROBLEMS:
# - Kaggle's daily AQI cannot give you genuine hourly AQI values.
# - City-level AQI cannot tell you which monitoring station produced a particular reading.
# - Your current AQICN data may not contain every pollutant available in Kaggle.
# - Converting daily observations into hourly observations by repeating values would create artificial data and mislead your models.

# ---

# We don't need every prediction target to have exactly the same historical coverage.

# weather data ~= 4 years + live data 
# AQI data === hourly live data only.

# our weather models can use four years of observations & AQI models will initially have less historical data.
# As live AQICN collection continues, AQI dataset will grow. we can also use reliable daily Kaggle data for separate daily forecasting experiments.


# importer script for externel AQI datasets and injestion to hopsworks

import json
import logging
from pathlib import Path

import pandas as pd

from src.feature_store.hopsworks_client import get_feature_store


logger = logging.getLogger(__name__)

CSV_PATH = Path("data/raw/aqicn_historical.csv")


def prepare_aqi_records(csv_path):
    df = pd.read_csv(csv_path)

    required_columns = [
        "station_id",
        "timestamp",
        "station",
        "aqi",
        "dominant_pollutant",
        "pm25",
        "pm10",
        "latitude",
        "longitude",
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing CSV columns: {sorted(missing)}"
        )

    df = df[required_columns].copy()

    # Convert all timestamps to timezone-naive UTC.
    df["timestamp"] = (
        pd.to_datetime(df["timestamp"], utc=True)
        .dt.tz_localize(None)
    )

    df["station_id"] = pd.to_numeric(
        df["station_id"],
        errors="raise",
    ).astype("int64")

    for column in [
        "aqi",
        "pm25",
        "pm10",
        "latitude",
        "longitude",
    ]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df["station"] = df["station"].astype(str).str.strip()

    ingestion_time = pd.Timestamp.now(
        tz="UTC"
    ).tz_localize(None)

    df["city"] = "Karachi"
    df["ingestion_timestamp"] = ingestion_time

    df["raw_payload_json"] = df.apply(
        lambda row: json.dumps(
            row[required_columns].to_dict(),
            default=str,
        ),
        axis=1,
    )

    return df[
        [
            "station_id",
            "timestamp",
            "ingestion_timestamp",
            "city",
            "station",
            "aqi",
            "dominant_pollutant",
            "pm25",
            "pm10",
            "latitude",
            "longitude",
            "raw_payload_json",
        ]
    ]


def upload_aqi_backfill(df):
    if df.empty:
        logger.warning("No AQI records to upload.")
        return

    fs = get_feature_store()

    feature_group = fs.get_feature_group(
        name="raw_aqi_observations",
        version=1,
    )

    feature_group.insert(
        df,
        write_options={"wait_for_job": True},
    )

    logger.info(
        "Uploaded %s historical AQI observations.",
        len(df),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    records = prepare_aqi_records(CSV_PATH)
    upload_aqi_backfill(records)
