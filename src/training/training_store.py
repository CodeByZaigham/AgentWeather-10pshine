"""Hopsworks persistence and latest-state reads for AgentWeather training runs.

The GitHub Actions workflow uses the Hopsworks Python engine. In this execution
mode, FeatureGroup.read(wallclock_time=...) is not supported by the deployed
Hopsworks environment. We therefore read the latest state with read() and use
content fingerprints to detect whether data changed after a training run was
prepared.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

FEATURE_GROUP_NAME = "karachi_city_features"
FEATURE_GROUP_VERSION = 1
TIME_TRAVEL_FORMAT = "DELTA"
TARGET_GROUP_NAME = "karachi_training_targets"
TARGET_GROUP_VERSION = 1
TRAINING_RUN_GROUP_NAME = "karachi_training_runs"
TRAINING_RUN_GROUP_VERSION = 1
BASELINE_METRICS_GROUP_NAME = "karachi_baseline_metrics"
BASELINE_METRICS_GROUP_VERSION = 1

logger = logging.getLogger(__name__)


def get_feature_store():
    """Open the configured Hopsworks Feature Store connection lazily."""
    return get_feature_store_client()


def get_feature_store_client():
    """Import the project connector only when a command needs Hopsworks."""
    from src.feature_store.hopsworks_client import get_feature_store as client_factory

    return client_factory()


def _get_group(fs, name: str, version: int):
    return fs.get_feature_group(name=name, version=version)


def assert_delta_feature_group(feature_group, name: str) -> None:
    """Fail early if a Feature Group is not configured for Delta time travel."""
    actual_format = getattr(feature_group, "time_travel_format", None)
    if str(actual_format).upper() != TIME_TRAVEL_FORMAT:
        raise RuntimeError(
            f"Feature Group '{name}' uses time_travel_format={actual_format!r}; "
            f"AgentWeather training expects '{TIME_TRAVEL_FORMAT}'. "
            "get_or_create_feature_group() does not change an existing group's "
            "storage format. Create a new Feature Group version or migrate the group."
        )


def get_or_create_delta_feature_group(
    fs,
    *,
    name: str,
    version: int,
    description: str,
    primary_key: list[str],
    event_time: str,
):
    """Get/create a non-online Delta Feature Group with project-wide defaults."""
    feature_group = fs.get_or_create_feature_group(
        name=name,
        version=version,
        description=description,
        primary_key=primary_key,
        event_time=event_time,
        online_enabled=False,
        time_travel_format=TIME_TRAVEL_FORMAT,
        stream=False,
        statistics_config=False,
    )
    assert_delta_feature_group(feature_group, name)
    return feature_group


def dataframe_fingerprint(
    dataframe: pd.DataFrame,
    *,
    columns: list[str],
    key_columns: tuple[str, ...] = ("city", "timestamp"),
) -> str:
    """Create a stable SHA-256 fingerprint for selected tabular content.

    Timestamps are normalized to UTC strings and numeric fields to float64 so
    that minor pandas dtype differences between write/read operations do not
    change the fingerprint. Rows are sorted by the primary key before hashing.
    """
    ordered_columns = list(dict.fromkeys([*key_columns, *columns]))
    missing = set(ordered_columns) - set(dataframe.columns)
    if missing:
        raise ValueError(
            f"Cannot fingerprint data; required columns are missing: {sorted(missing)}"
        )

    normalized = dataframe[ordered_columns].copy()

    if "city" in normalized.columns:
        normalized["city"] = normalized["city"].astype(str).str.strip()

    for column in ("timestamp", "target_timestamp"):
        if column in normalized.columns:
            normalized[column] = (
                pd.to_datetime(normalized[column], utc=True, errors="coerce")
                .dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            )

    non_temporal_columns = [
        column
        for column in normalized.columns
        if column not in {"city", "timestamp", "target_timestamp"}
    ]
    for column in non_temporal_columns:
        values = pd.to_numeric(normalized[column], errors="coerce").astype("float64")
        values = values.replace([np.inf, -np.inf], np.nan)
        normalized[column] = values.round(12)

    sort_columns = [column for column in key_columns if column in normalized.columns]
    normalized = normalized.sort_values(sort_columns).reset_index(drop=True)
    payload = normalized.to_json(
        orient="records",
        date_format="iso",
        double_precision=15,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def persist_training_run(fs, run_record: dict) -> None:
    """Persist training-run metadata and the data-integrity fingerprints."""
    run_group = get_or_create_delta_feature_group(
        fs,
        name=TRAINING_RUN_GROUP_NAME,
        version=TRAINING_RUN_GROUP_VERSION,
        description=(
            "AgentWeather training-run metadata, Feature Group versions, latest-read "
            "timestamps, content fingerprints, split policy and data readiness."
        ),
        primary_key=["run_id"],
        event_time="created_at",
    )

    record = dict(run_record)
    record["created_at"] = pd.to_datetime(
        record["created_at"], utc=True
    ).tz_localize(None)
    run_df = pd.DataFrame([record])

    run_group.insert(
        run_df,
        overwrite=False,
        operation="upsert",
        write_options={"wait_for_job": True},
    )
    logger.info("Persisted training run %s to Hopsworks.", record["run_id"])


def load_training_run(fs, run_id: str | None = None) -> dict:
    """Load a selected training run or the most recently created run."""
    run_group = _get_group(
        fs,
        TRAINING_RUN_GROUP_NAME,
        TRAINING_RUN_GROUP_VERSION,
    )
    assert_delta_feature_group(run_group, TRAINING_RUN_GROUP_NAME)
    runs = run_group.read()

    if runs is None or runs.empty:
        raise RuntimeError(
            f"Hopsworks Feature Group '{TRAINING_RUN_GROUP_NAME}' is empty. "
            "Run `python -m src.training.prepare_training_data` first."
        )

    required = {"run_id", "created_at"}
    missing = required - set(runs.columns)
    if missing:
        raise ValueError(
            f"'{TRAINING_RUN_GROUP_NAME}' is missing required columns: {sorted(missing)}"
        )

    runs = runs.copy()
    runs["run_id"] = runs["run_id"].astype(str)
    runs["created_at"] = pd.to_datetime(runs["created_at"], utc=True)

    if run_id is not None:
        selected = runs.loc[runs["run_id"] == str(run_id)]
        if selected.empty:
            raise ValueError(f"Training run '{run_id}' was not found in Hopsworks.")
        row = selected.sort_values("created_at").iloc[-1]
    else:
        row = runs.sort_values("created_at").iloc[-1]

    record = row.to_dict()
    for key in (
        "feature_columns_json",
        "target_metadata_json",
        "split_policy_json",
        "minimum_rows_json",
    ):
        value = record.get(key)
        if isinstance(value, str):
            record[key.removesuffix("_json")] = json.loads(value)
        elif value is None or pd.isna(value):
            record[key.removesuffix("_json")] = {}
        else:
            record[key.removesuffix("_json")] = value

    required_integrity_fields = {
        "feature_data_hash",
        "target_data_hash",
        "feature_timestamp_start",
        "feature_timestamp_end",
        "source_rows",
    }
    missing_integrity = required_integrity_fields - set(record)
    if missing_integrity:
        raise RuntimeError(
            "This training-run record predates the Python-engine-compatible "
            f"snapshot validation fields: {sorted(missing_integrity)}. Run "
            "`python -m src.training.prepare_training_data` again to create a new run."
        )

    return record


def read_run_feature_and_target_data(
    fs,
    run_record: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read latest Feature Group state without unsupported time-travel queries.

    The GitHub Actions job uses the Hopsworks Python engine, whose current
    environment rejects incremental/time-travel reads. We read the latest
    states, then load_training_frame() filters them to the training run's
    recorded timestamp range and verifies content hashes. If relevant rows
    have changed, evaluation fails rather than silently using different data.
    """
    feature_group = _get_group(
        fs,
        str(run_record.get("feature_group_name", FEATURE_GROUP_NAME)),
        int(run_record.get("feature_group_version", FEATURE_GROUP_VERSION)),
    )
    target_group = _get_group(
        fs,
        str(run_record.get("target_group_name", TARGET_GROUP_NAME)),
        int(run_record.get("target_group_version", TARGET_GROUP_VERSION)),
    )
    assert_delta_feature_group(feature_group, FEATURE_GROUP_NAME)
    assert_delta_feature_group(target_group, TARGET_GROUP_NAME)

    logger.info(
        "Reading latest state of %s v%s using the Hopsworks Python engine.",
        FEATURE_GROUP_NAME,
        FEATURE_GROUP_VERSION,
    )
    features = feature_group.read()

    logger.info(
        "Reading latest state of %s v%s using the Hopsworks Python engine.",
        TARGET_GROUP_NAME,
        TARGET_GROUP_VERSION,
    )
    targets = target_group.read()

    if features is None or features.empty:
        raise RuntimeError("The processed Hopsworks Feature Group is empty.")
    if targets is None or targets.empty:
        raise RuntimeError("The Hopsworks training-target Feature Group is empty.")

    return features, targets


def load_training_frame(
    fs,
    run_record: dict,
    expected_city: str = "Karachi",
    horizon_hours: int = 24,
) -> tuple[pd.DataFrame, list[str]]:
    """Reconstruct and integrity-check the data used by a training run."""
    from src.preprocessing.target_engineering import TARGET_MAPPING
    from src.training.data_validation import (
        get_numeric_feature_columns,
        validate_processed_features,
        validate_target_timestamps,
    )

    features, targets = read_run_feature_and_target_data(fs, run_record)

    recorded_columns = run_record.get("feature_columns")
    if not recorded_columns:
        raise RuntimeError(
            "The training run has no recorded feature-column list. Re-run data preparation."
        )
    feature_columns = list(recorded_columns)

    end_timestamp = pd.to_datetime(
        run_record["feature_timestamp_end"], utc=True, errors="raise"
    )
    start_timestamp = pd.to_datetime(
        run_record["feature_timestamp_start"], utc=True, errors="raise"
    )
    expected_rows = int(run_record["source_rows"])

    features = features.copy()
    features["city"] = features["city"].astype(str).str.strip()
    features["timestamp"] = pd.to_datetime(
        features["timestamp"], utc=True, errors="coerce"
    )
    features = features.loc[
        features["timestamp"].between(start_timestamp, end_timestamp, inclusive="both")
    ].copy()

    if len(features) != expected_rows:
        raise RuntimeError(
            "The latest processed Feature Group no longer has the same rows as "
            f"training run {run_record['run_id']}: expected {expected_rows}, "
            f"found {len(features)} in the recorded timestamp interval. Re-run "
            "prepare_training_data.py and evaluate the new run."
        )

    features = validate_processed_features(
        features,
        expected_city=expected_city,
    )

    missing_feature_columns = set(feature_columns) - set(features.columns)
    if missing_feature_columns:
        raise ValueError(
            "The current processed Feature Group is missing model input columns "
            f"recorded by the training run: {sorted(missing_feature_columns)}"
        )

    current_feature_hash = dataframe_fingerprint(
        features,
        columns=feature_columns,
    )
    if current_feature_hash != str(run_record["feature_data_hash"]):
        raise RuntimeError(
            "The processed feature values have changed since this training run "
            "was prepared. The Python engine cannot retrieve the old Delta "
            "snapshot. Run prepare_training_data.py again and evaluate/train "
            "against the newly created run."
        )

    required_target_columns = {
        "city",
        "timestamp",
        "target_timestamp",
        *TARGET_MAPPING.keys(),
    }
    missing_target_columns = required_target_columns - set(targets.columns)
    if missing_target_columns:
        raise ValueError(
            "Persisted target Feature Group is missing columns: "
            f"{sorted(missing_target_columns)}"
        )

    targets = targets.copy()
    targets["city"] = targets["city"].astype(str).str.strip()
    for column in ("timestamp", "target_timestamp"):
        targets[column] = pd.to_datetime(
            targets[column], utc=True, errors="coerce"
        )
    if targets[["timestamp", "target_timestamp"]].isna().any().any():
        raise ValueError("Persisted target Feature Group contains invalid timestamps.")
    targets = targets.loc[
        targets["timestamp"].between(start_timestamp, end_timestamp, inclusive="both")
    ].copy()

    if len(targets) != expected_rows:
        raise RuntimeError(
            "The latest target Feature Group no longer has the same rows as "
            f"training run {run_record['run_id']}: expected {expected_rows}, "
            f"found {len(targets)} in the recorded timestamp interval. Re-run "
            "prepare_training_data.py and evaluate the new run."
        )

    if targets.duplicated(subset=["city", "timestamp"]).any():
        raise ValueError(
            "Persisted target Feature Group contains duplicate city/timestamp keys."
        )

    target_columns = [
        "city",
        "timestamp",
        "target_timestamp",
        *TARGET_MAPPING.keys(),
    ]
    targets_for_hash = targets[target_columns].copy()
    current_target_hash = dataframe_fingerprint(
        targets_for_hash,
        columns=["target_timestamp", *TARGET_MAPPING.keys()],
    )
    if current_target_hash != str(run_record["target_data_hash"]):
        raise RuntimeError(
            "The persisted target labels have changed since this training run "
            "was prepared. Re-run prepare_training_data.py and use the new run ID."
        )

    targets = targets[target_columns]
    joined = features.merge(
        targets,
        on=["city", "timestamp"],
        how="left",
        validate="one_to_one",
    )

    if joined["target_timestamp"].isna().any():
        raise RuntimeError(
            "Some processed feature rows have no matching persisted target labels. "
            "Re-run prepare_training_data.py before evaluation."
        )

    validate_target_timestamps(joined, horizon_hours=horizon_hours)

    # Recheck that the run's feature columns are still numeric and available.
    numeric_columns = get_numeric_feature_columns(
        features,
        excluded_columns={"city", "timestamp", "target_timestamp", *TARGET_MAPPING.keys()},
    )
    if set(feature_columns) - set(numeric_columns):
        raise ValueError("One or more recorded feature columns are no longer numeric.")

    return joined, feature_columns


def persist_baseline_metrics(fs, metrics: pd.DataFrame) -> None:
    """Persist baseline evaluation metrics in a dedicated Delta Feature Group."""
    if metrics.empty:
        raise ValueError("Cannot persist an empty baseline metrics DataFrame.")

    group = get_or_create_delta_feature_group(
        fs,
        name=BASELINE_METRICS_GROUP_NAME,
        version=BASELINE_METRICS_GROUP_VERSION,
        description=(
            "AgentWeather 24-hour persistence baseline metrics by training "
            "run, target and chronological split."
        ),
        primary_key=["run_id", "target", "split"],
        event_time="evaluation_timestamp",
    )

    persisted = metrics.copy()
    persisted["evaluation_timestamp"] = pd.to_datetime(
        persisted["evaluation_timestamp"], utc=True
    ).dt.tz_localize(None)

    if "n_samples" in persisted.columns:
        persisted["n_samples"] = pd.to_numeric(
            persisted["n_samples"], errors="coerce"
        ).fillna(0).astype("int64")

    numeric_columns = [
        "rmse", "mae", "r2", "sin_rmse", "sin_mae", "sin_r2",
        "cos_rmse", "cos_mae", "cos_r2", "circular_mae_degrees",
        "circular_rmse_degrees",
    ]
    for column in numeric_columns:
        if column in persisted.columns:
            persisted[column] = pd.to_numeric(
                persisted[column], errors="coerce"
            ).astype(float)

    group.insert(
        persisted,
        overwrite=False,
        operation="upsert",
        write_options={"wait_for_job": True},
    )
    logger.info(
        "Persisted %s baseline metric records to %s.",
        len(persisted),
        BASELINE_METRICS_GROUP_NAME,
    )


def utc_iso(value: datetime) -> str:
    """Return a normalized UTC ISO-8601 timestamp for Feature Group metadata."""
    return value.astimezone(timezone.utc).isoformat()
