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



