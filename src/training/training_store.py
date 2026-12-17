"""Hopsworks persistence and snapshot reads for AgentWeather training runs."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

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
    # Avoid importing or connecting to Hopsworks until a pipeline command runs.
    from src.feature_store.hopsworks_client import get_feature_store as client_factory

    return client_factory()


def _parse_wallclock_time(value: Any) -> datetime:
    """Parse an ISO timestamp saved in a training-run Feature Group."""
    timestamp = pd.to_datetime(value, utc=True, errors="raise")
    return timestamp.to_pydatetime()


def _get_group(fs, name: str, version: int):
    return fs.get_feature_group(name=name, version=version)


def assert_delta_feature_group(feature_group, name: str) -> None:
    """Fail early if a Feature Group is not configured for Delta time travel."""
    actual_format = getattr(feature_group, "time_travel_format", None)
    if str(actual_format).upper() != TIME_TRAVEL_FORMAT:
        raise RuntimeError(
            f"Feature Group '{name}' uses time_travel_format={actual_format!r}; "
            f"AgentWeather training expects '{TIME_TRAVEL_FORMAT}'. "
            "Hopsworks get_or_create_feature_group() does not modify the metadata "
            "of an existing Feature Group. Create a new Feature Group version with "
            "DELTA or migrate the existing group before continuing."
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


def persist_training_run(
    fs,
    run_record: dict,
) -> None:
    """Persist run metadata and Delta time-travel references in Hopsworks."""
    run_group = get_or_create_delta_feature_group(
        fs,
        name=TRAINING_RUN_GROUP_NAME,
        version=TRAINING_RUN_GROUP_VERSION,
        description=(
            "AgentWeather training-run metadata, source Feature Group "
            "versions, Delta snapshot references, split policy and data readiness."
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

    if "run_id" not in runs.columns or "created_at" not in runs.columns:
        raise ValueError(
            f"'{TRAINING_RUN_GROUP_NAME}' must contain run_id and created_at."
        )

    runs = runs.copy()
    runs["run_id"] = runs["run_id"].astype(str)
    runs["created_at"] = pd.to_datetime(runs["created_at"], utc=True)

    if run_id is not None:
        selected = runs.loc[runs["run_id"] == str(run_id)]
        if selected.empty:
            raise ValueError(
                f"Training run '{run_id}' was not found in Hopsworks."
            )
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
        elif pd.isna(value):
            record[key.removesuffix("_json")] = {}
        else:
            record[key.removesuffix("_json")] = value

    return record


def read_run_feature_and_target_data(
    fs,
    run_record: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read feature and label Feature Groups at the exact run snapshots.

    The two Delta Feature Groups have independent transaction histories, so
    the run record stores a separate wall-clock time for each. Falling back to
    their latest state is deliberately not allowed: it would break reproducibility.
    """
    feature_snapshot_time = _parse_wallclock_time(
        run_record["feature_read_wallclock_time"]
    )
    target_snapshot_time = _parse_wallclock_time(
        run_record["target_read_wallclock_time"]
    )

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
        "Reading %s v%s as of %s",
        FEATURE_GROUP_NAME,
        FEATURE_GROUP_VERSION,
        feature_snapshot_time.isoformat(),
    )
    try:
        features = feature_group.read(wallclock_time=feature_snapshot_time)
    except Exception as exc:
        raise RuntimeError(
            "Could not read the recorded processed-feature Delta snapshot. "
            "The referenced Delta files may have been removed by a VACUUM operation. "
            "No fallback to the latest data was attempted."
        ) from exc

    logger.info(
        "Reading %s v%s as of %s",
        TARGET_GROUP_NAME,
        TARGET_GROUP_VERSION,
        target_snapshot_time.isoformat(),
    )
    try:
        targets = target_group.read(wallclock_time=target_snapshot_time)
    except Exception as exc:
        raise RuntimeError(
            "Could not read the recorded training-target Delta snapshot. "
            "The referenced Delta files may have been removed by a VACUUM operation. "
            "No fallback to the latest data was attempted."
        ) from exc

    if features is None or features.empty:
        raise RuntimeError("The selected Hopsworks feature snapshot is empty.")
    if targets is None or targets.empty:
        raise RuntimeError("The selected Hopsworks target snapshot is empty.")

    return features, targets


def load_training_frame(
    fs,
    run_record: dict,
    expected_city: str = "Karachi",
    horizon_hours: int = 24,
) -> tuple[pd.DataFrame, list[str]]:
    """Reconstruct model-ready rows from the two pinned Hopsworks snapshots."""
    from src.preprocessing.target_engineering import TARGET_MAPPING
    from src.training.data_validation import (
        get_numeric_feature_columns,
        validate_processed_features,
        validate_target_timestamps,
    )

    features, targets = read_run_feature_and_target_data(fs, run_record)
    features = features.copy()
    features["city"] = features["city"].astype(str).str.strip()
    features = validate_processed_features(
        features,
        expected_city=expected_city,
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
            targets[column],
            utc=True,
            errors="coerce",
        )
    if targets[["timestamp", "target_timestamp"]].isna().any().any():
        raise ValueError("Persisted target Feature Group contains invalid timestamps.")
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
    targets = targets[target_columns]

    joined = features.merge(
        targets,
        on=["city", "timestamp"],
        how="left",
        validate="one_to_one",
    )

    missing_target_rows = int(joined["target_timestamp"].isna().sum())
    if missing_target_rows:
        raise ValueError(
            f"{missing_target_rows} processed feature rows have no matching persisted "
            "target record. Re-run prepare_training_data.py before evaluation."
        )

    validate_target_timestamps(joined, horizon_hours=horizon_hours)

    excluded_columns = {
        "city",
        "timestamp",
        "target_timestamp",
        *TARGET_MAPPING.keys(),
    }
    feature_columns = get_numeric_feature_columns(
        features,
        excluded_columns=excluded_columns,
    )

    recorded_columns = run_record.get("feature_columns")
    if recorded_columns:
        recorded_columns = list(recorded_columns)
        missing_recorded = set(recorded_columns) - set(features.columns)
        if missing_recorded:
            raise ValueError(
                "The pinned feature snapshot does not contain all feature columns "
                f"recorded for this run: {sorted(missing_recorded)}"
            )
        feature_columns = recorded_columns

    if not feature_columns:
        raise ValueError("No numeric model input features were found in Hopsworks.")

    return joined, feature_columns


def persist_baseline_metrics(fs, metrics: pd.DataFrame) -> None:
    """Persist baseline evaluation metrics in a dedicated Feature Group."""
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

    # Ensure metric columns have a numeric dtype, with missing metrics stored
    # as NaN rather than Python None / mixed object columns.
    if "n_samples" in persisted.columns:
        persisted["n_samples"] = pd.to_numeric(
            persisted["n_samples"], errors="coerce"
        ).fillna(0).astype("int64")

    numeric_columns = [
        "rmse",
        "mae",
        "r2",
        "sin_rmse",
        "sin_mae",
        "sin_r2",
        "cos_rmse",
        "cos_mae",
        "cos_r2",
        "circular_mae_degrees",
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
