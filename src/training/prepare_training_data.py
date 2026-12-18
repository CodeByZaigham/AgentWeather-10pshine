"""Generate and persist AgentWeather's fixed 24-hour-ahead target labels."""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.preprocessing.target_engineering import TARGET_MAPPING, create_targets
from src.training.data_validation import (
    get_numeric_feature_columns,
    validate_processed_features,
    validate_target_timestamps,
)
from src.training.training_data import (
    HORIZON_HOURS,
    MIN_TEST_ROWS,
    MIN_TRAINING_ROWS,
    MIN_VALIDATION_ROWS,
    build_training_datasets,
)
from src.training.training_store import (
    FEATURE_GROUP_NAME,
    FEATURE_GROUP_VERSION,
    TARGET_GROUP_NAME,
    TARGET_GROUP_VERSION,
    assert_delta_feature_group,
    dataframe_fingerprint,
    get_feature_store,
    get_or_create_delta_feature_group,
    persist_training_run,
    utc_iso,
)

EXPECTED_CITY = "Karachi"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def read_processed_features():
    """Read the latest processed feature state using the Hopsworks Python engine.

    Important: the GitHub Actions connection uses engine="python". In the
    current Hopsworks environment, reads with wallclock_time are rejected as
    unsupported incremental queries. Calling read() without a timestamp is
    supported and returns the latest Feature Group state.
    """
    fs = get_feature_store()
    feature_group = fs.get_feature_group(
        name=FEATURE_GROUP_NAME,
        version=FEATURE_GROUP_VERSION,
    )
    assert_delta_feature_group(feature_group, FEATURE_GROUP_NAME)

    logger.info(
        "Reading latest state of %s v%s (Hopsworks Python engine)...",
        FEATURE_GROUP_NAME,
        FEATURE_GROUP_VERSION,
    )
    features = feature_group.read()
    feature_read_at = datetime.now(timezone.utc)

    if features is None or features.empty:
        raise ValueError(
            f"Hopsworks Feature Group '{FEATURE_GROUP_NAME}' is empty."
        )

    logger.info("Retrieved %s processed feature rows.", len(features))
    return fs, features, feature_read_at


def prepare_target_snapshot(features: pd.DataFrame) -> pd.DataFrame:
    """Validate features and create labels exactly 24 hours ahead."""
    features = validate_processed_features(
        features,
        expected_city=EXPECTED_CITY,
    )

    numeric_columns = features.select_dtypes(include=["number"]).columns
    features[numeric_columns] = features[numeric_columns].replace(
        [np.inf, -np.inf], np.nan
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

    targeted = create_targets(features, horizon=HORIZON_HOURS)
    validate_target_timestamps(targeted, horizon_hours=HORIZON_HOURS)
    return targeted


def persist_targets_to_feature_store(
    fs,
    targeted: pd.DataFrame,
) -> datetime:
    """Upsert target labels and return the time at which the write completed."""
    target_columns = [
        "city",
        "timestamp",
        "target_timestamp",
        *TARGET_MAPPING.keys(),
    ]
    target_records = targeted[target_columns].copy()

    # Keep Hopsworks timestamps UTC-naive, matching the existing project schema.
    for column in ("timestamp", "target_timestamp"):
        target_records[column] = (
            pd.to_datetime(target_records[column], utc=True).dt.tz_localize(None)
        )

    target_group = get_or_create_delta_feature_group(
        fs,
        name=TARGET_GROUP_NAME,
        version=TARGET_GROUP_VERSION,
        description=(
            "Karachi training labels shifted exactly 24 hours ahead from "
            "karachi_city_features."
        ),
        primary_key=["city", "timestamp"],
        event_time="timestamp",
    )
    target_group.insert(
        target_records,
        overwrite=False,
        operation="upsert",
        write_options={"wait_for_job": True},
    )

    target_write_completed_at = datetime.now(timezone.utc)
    logger.info(
        "Persisted %s target rows to %s.",
        len(target_records),
        TARGET_GROUP_NAME,
    )
    return target_write_completed_at


def _prepare_run_metadata(
    targeted: pd.DataFrame,
    feature_columns: list[str],
    target_metadata: dict,
    forecast_inputs: pd.DataFrame,
    feature_read_at: datetime,
    target_write_completed_at: datetime,
) -> dict:
    """Build metadata describing the Python-engine read and its data hashes."""
    created_at = datetime.now(timezone.utc)
    run_id = created_at.strftime("%Y%m%dT%H%M%S%fZ")

    feature_hash = dataframe_fingerprint(
        targeted,
        columns=feature_columns,
    )
    target_hash = dataframe_fingerprint(
        targeted,
        columns=["target_timestamp", *TARGET_MAPPING.keys()],
    )

    return {
        "run_id": run_id,
        "created_at": created_at,
        "city": EXPECTED_CITY,
        "horizon_hours": HORIZON_HOURS,
        "feature_group_name": FEATURE_GROUP_NAME,
        "feature_group_version": FEATURE_GROUP_VERSION,
        "feature_time_travel_format": "DELTA",
        "feature_read_mode": "latest_python_engine_state",
        "feature_read_at": utc_iso(feature_read_at),
        "feature_data_hash": feature_hash,
        "target_group_name": TARGET_GROUP_NAME,
        "target_group_version": TARGET_GROUP_VERSION,
        "target_time_travel_format": "DELTA",
        "target_read_mode": "latest_python_engine_state_after_upsert",
        "target_write_completed_at": utc_iso(target_write_completed_at),
        "target_data_hash": target_hash,
        "source_rows": int(len(targeted)),
        "feature_timestamp_start": targeted["timestamp"].min().isoformat(),
        "feature_timestamp_end": targeted["timestamp"].max().isoformat(),
        "forecast_only_rows": int(len(forecast_inputs)),
        "forecast_timestamp_start": forecast_inputs["target_timestamp"].min().isoformat(),
        "forecast_timestamp_end": forecast_inputs["target_timestamp"].max().isoformat(),
        "feature_columns_json": json.dumps(feature_columns),
        "target_metadata_json": json.dumps(target_metadata, default=str),
        "split_policy_json": json.dumps(
            {
                "method": "chronological per target based on target_timestamp",
                "train_ratio": 0.70,
                "validation_ratio": 0.15,
                "test_ratio": 0.15,
                "shuffle": False,
                "purge_gap_hours": HORIZON_HOURS,
                "ratios_apply_before_purge": True,
                "purge_rule": (
                    "Validation and test forecast origins start at least 24 hours "
                    "after their nominal split boundary so preceding split labels "
                    "have matured. The gap is time-based, not row-count-based."
                ),
            }
        ),
        "minimum_rows_json": json.dumps(
            {
                "train": MIN_TRAINING_ROWS,
                "validation": MIN_VALIDATION_ROWS,
                "test": MIN_TEST_ROWS,
            }
        ),
        "git_commit": os.getenv("GITHUB_SHA") or "local",
        "run_status": "prepared",
    }


def run_preparation() -> str:
    """Prepare targets and record an integrity-checked latest-state training run.

    The production path does not read or write local files. Because the Python
    engine cannot perform the wall-clock time-travel query in this environment,
    the run stores content fingerprints. Later reads use the latest state but
    fail if any data inside the run's timestamp range has changed.
    """
    fs, raw_features, feature_read_at = read_processed_features()
    targeted = prepare_target_snapshot(raw_features)

    latest_observation_timestamp = targeted["timestamp"].max()
    excluded_columns = {
        "city",
        "timestamp",
        "target_timestamp",
        *TARGET_MAPPING.keys(),
    }
    feature_columns = get_numeric_feature_columns(
        targeted,
        excluded_columns=excluded_columns,
    )
    if not feature_columns:
        raise ValueError("No numeric model input features were found.")

    forecast_mask = (
        targeted["target_timestamp"] > latest_observation_timestamp
    )
    forecast_inputs = targeted.loc[forecast_mask].copy()
    if len(forecast_inputs) != HORIZON_HOURS:
        raise ValueError(
            "Expected exactly 24 newest forecast-only rows, but found "
            f"{len(forecast_inputs)}. Check the hourly feature timeline."
        )

    target_write_completed_at = persist_targets_to_feature_store(fs, targeted)

    # Build target-specific chronological splits and record readiness metadata.
    # These split frames are used in this process only; Hopsworks remains the
    # persistent source of features and labels.
    _, target_metadata = build_training_datasets(
        joined_data=targeted,
        feature_columns=feature_columns,
        latest_observation_timestamp=latest_observation_timestamp,
        horizon_hours=HORIZON_HOURS,
    )

    run_record = _prepare_run_metadata(
        targeted=targeted,
        feature_columns=feature_columns,
        target_metadata=target_metadata,
        forecast_inputs=forecast_inputs,
        feature_read_at=feature_read_at,
        target_write_completed_at=target_write_completed_at,
    )
    persist_training_run(fs, run_record)

    logger.info("Training data preparation completed.")
    logger.info("Training run ID: %s", run_record["run_id"])
    logger.info(
        "Feature rows: %s | forecast-only rows: %s",
        len(targeted),
        len(forecast_inputs),
    )
    logger.info("Feature data fingerprint: %s", run_record["feature_data_hash"])
    logger.info("Target data fingerprint: %s", run_record["target_data_hash"])

    for target_name, info in target_metadata.items():
        logger.info(
            "%s: labeled=%s, train=%s, validation=%s, test=%s, eligible=%s",
            target_name,
            info["labeled_rows"],
            info["train_rows"],
            info["validation_rows"],
            info["test_rows"],
            info["eligible_for_model_training"],
        )

    return run_record["run_id"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare AgentWeather training labels and persist an integrity-checked "
            "Hopsworks training-run record."
        )
    )
    parser.parse_args()
    run_preparation()


if __name__ == "__main__":
    main()
