"""Build reproducible, target-specific training datasets from Hopsworks."""

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.target_engineering import (
    TARGET_MAPPING,
    create_targets,
)
from src.training.data_validation import (
    get_numeric_feature_columns,
    validate_processed_features,
    validate_target_timestamps,
)


FEATURE_GROUP_NAME = "karachi_city_features"
FEATURE_GROUP_VERSION = 1
TARGET_GROUP_NAME = "karachi_training_targets"
TARGET_GROUP_VERSION = 1
HORIZON_HOURS = 24
EXPECTED_CITY = "Karachi"

SNAPSHOT_ROOT = Path("data/training/snapshots")

# These are initial data-readiness gates, not model hyperparameters.
# AQI should remain in the prepared datasets, but its current coverage is
# far below these thresholds and must not be used to train a misleading model.
MIN_TRAINING_ROWS = 500
MIN_VALIDATION_ROWS = 100
MIN_TEST_ROWS = 100

SINGLE_TARGETS = {
    "aqi": "target_aqi",
    "temperature": "target_temperature",
    "precipitation": "target_precipitation",
    "rain_probability": "target_rain_probability",
    "humidity": "target_humidity",
    "uv_index": "target_uv_index",
    "wind_speed": "target_wind_speed",
}

WIND_DIRECTION_TARGETS = [
    "target_wind_sin",
    "target_wind_cos",
]
WIND_DIRECTION_BASELINES = [
    "wind_sine",
    "wind_cosine",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def read_processed_features():
    """Read the latest engineered hourly observations from Hopsworks."""
    # Import lazily so data-preparation helpers can be tested without opening
    # a Hopsworks session just because this module was imported.
    from src.feature_store.hopsworks_client import get_feature_store

    fs = get_feature_store()

    logger.info(
        "Reading Feature Group %s, version %s...",
        FEATURE_GROUP_NAME,
        FEATURE_GROUP_VERSION,
    )

    feature_group = fs.get_feature_group(
        name=FEATURE_GROUP_NAME,
        version=FEATURE_GROUP_VERSION,
    )

    features = feature_group.read()

    logger.info("Retrieved %s processed feature rows.", len(features))
    return fs, features


