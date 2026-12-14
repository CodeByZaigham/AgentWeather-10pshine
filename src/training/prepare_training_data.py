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

def prepare_target_snapshot(features: pd.DataFrame) -> pd.DataFrame:
    """Validate features and create the required fixed 24-hour-ahead labels."""
    features = validate_processed_features(
        features,
        expected_city=EXPECTED_CITY,
    )

    # Replace invalid numeric infinities with missing values. Do not impute
    # feature values or target labels here; model-specific imputers will be
    # fitted on the training split only.
    numeric_columns = features.select_dtypes(include=["number"]).columns
    features[numeric_columns] = features[numeric_columns].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    existing_targets = [
        column for column in TARGET_MAPPING if column in features.columns
    ]
    if existing_targets:
        raise ValueError(
            "The processed Feature Group unexpectedly already contains target "
            f"columns: {existing_targets}. Keep generated labels in the separate "
            f"'{TARGET_GROUP_NAME}' Feature Group."
        )

    targeted = create_targets(
        features,
        horizon=HORIZON_HOURS,
    )

    validate_target_timestamps(
        targeted,
        horizon_hours=HORIZON_HOURS,
    )

    return targeted


def persist_targets_to_feature_store(
    fs,
    targeted: pd.DataFrame,
) -> None:
    """Persist target labels separately from the engineered feature group."""
    target_columns = [
        "city",
        "timestamp",
        "target_timestamp",
        *TARGET_MAPPING.keys(),
    ]

    target_records = targeted[target_columns].copy()

    # Hopsworks event-time columns are stored as UTC timestamps without a
    # timezone marker in this project. Keep the local Parquet snapshot UTC-aware.
    for column in ["timestamp", "target_timestamp"]:
        target_records[column] = (
            pd.to_datetime(target_records[column], utc=True)
            .dt.tz_localize(None)
        )

    target_group = fs.get_or_create_feature_group(
        name=TARGET_GROUP_NAME,
        version=TARGET_GROUP_VERSION,
        description=(
            "Karachi training labels shifted exactly 24 hours ahead from "
            "karachi_city_features"
        ),
        primary_key=["city", "timestamp"],
        event_time="timestamp",
        online_enabled=False,
        time_travel_format="DELTA",
        stream=False,
        statistics_config=False,
    )

    target_group.insert(
        target_records,
        overwrite=False,
        operation="upsert",
        write_options={"wait_for_job": True},
    )

    logger.info(
        "Persisted %s target rows to Feature Group %s.",
        len(target_records),
        TARGET_GROUP_NAME,
    )

