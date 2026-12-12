import argparse
import logging

import pandas as pd

from src.feature_store.hopsworks_client import get_feature_store

from src.preprocessing.data_cleaning import (
    clean_weather_data,
    clean_aqi_data,
)

from src.preprocessing.aqi_aggregation import (
    aggregate_aqi_by_hour,
)

from src.preprocessing.feature_engineering import (
    build_features,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
)

logger = logging.getLogger(__name__)


def read_raw_data():
    fs = get_feature_store()

    logger.info("Reading raw weather Feature Group...")

    weather_fg = fs.get_feature_group(
        name="raw_weather_observations",
        version=1,
    )

    weather_df = weather_fg.read()

    logger.info(
        "Weather rows retrieved: %s",
        len(weather_df),
    )

    logger.info("Reading raw AQI Feature Group...")

    aqi_fg = fs.get_feature_group(
        name="raw_aqi_observations",
        version=1,
    )

    aqi_df = aqi_fg.read()

    logger.info(
        "AQI rows retrieved: %s",
        len(aqi_df),
    )

    return weather_df, aqi_df


def upload_features(features):
    fs = get_feature_store()

    feature_group = fs.get_or_create_feature_group(
        name="karachi_city_features",
        version=1,
        description=(
            "Hourly cleaned and engineered Karachi "
            "weather and air quality features"
        ),
        primary_key=["city", "timestamp"],
        event_time="timestamp",
        online_enabled=False,
        time_travel_format="DELTA",
        stream=False,
        statistics_config=False
    )

    feature_group.insert(
        features,
        write_options={"wait_for_job": True},
    )

    logger.info(
        "Uploaded %s processed feature rows to Hopsworks.",
        len(features),
    )


def run_preprocessing(full=False, lookback_days=7):
    weather_raw, aqi_raw = read_raw_data()

    if weather_raw.empty:
        raise ValueError("Raw weather Feature Group is empty.")

    logger.info("Cleaning weather observations...")
    weather = clean_weather_data(weather_raw)

    logger.info("Cleaning AQI observations...")
    aqi = clean_aqi_data(aqi_raw)

    logger.info("Aggregating AQI by hour...")
    aqi_hourly = aggregate_aqi_by_hour(aqi)

    logger.info("Engineering combined features...")
    features = build_features(
        weather,
        aqi_hourly,
    )

    if features.empty:
        raise ValueError("Preprocessing produced no features.")

    # Initial run: upload the complete historical dataset.
    # Later runs: recompute using all history but update only
    # the most recent window in the Feature Group.
    if not full:
        latest_timestamp = features["timestamp"].max()

        cutoff = (
            latest_timestamp
            - pd.Timedelta(days=lookback_days)
        )

        features = features[
            features["timestamp"] >= cutoff
        ].copy()

    # Remove raw or unnecessary columns from the output.
    output_columns = [
        "city",
        "timestamp",
        "temperature",
        "humidity",
        "precipitation",
        "precipitation_probability",
        "uv_index",
        "wind_speed",
        "wind_sine",
        "wind_cosine",
        "aqi_mean",
        "aqi_median",
        "aqi_max",
        "aqi_min",
        "aqi_std",
        "station_count",
        "pm25_mean",
        "pm25_max",
        "pm10_mean",
        "pm10_max",
        "aqi_available",
        "hour",
        "day",
        "day_of_week",
        "month",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "month_sin",
        "month_cos",
    ]

    # Include derived change and rolling features.
    derived_columns = [
        column
        for column in features.columns
        if (
            column.endswith("_change_1h")
            or "_rolling_" in column
        )
    ]

    output_columns += derived_columns

    features = features[
        output_columns
    ].copy()

    logger.info(
        "Final feature dataset shape: %s",
        features.shape,
    )

    logger.info(
        "Feature date range: %s to %s",
        features["timestamp"].min(),
        features["timestamp"].max(),
    )

    logger.info(
        "Rows with AQI observations: %s",
        features["aqi_available"].sum(),
    )

    logger.info(
        "Rows without AQI observations: %s",
        (features["aqi_available"] == 0).sum(),
    )

    upload_features(features)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--full",
        action="store_true",
        help="Process and upload the complete historical dataset.",
    )

    parser.add_argument(
        "--lookback-days",
        type=int,
        default=7,
        help="Number of recent days to update during normal runs.",
    )

    args = parser.parse_args()

    if args.lookback_days < 1:
        parser.error("--lookback-days must be at least 1")

    run_preprocessing(
        full=args.full,
        lookback_days=args.lookback_days,
    )


