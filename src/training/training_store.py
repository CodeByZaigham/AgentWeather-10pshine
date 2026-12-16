"""Hopsworks persistence and snapshot reads for AgentWeather training runs."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

import pandas as pd

FEATURE_GROUP_NAME = "karachi_city_features"
FEATURE_GROUP_VERSION = 1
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


def persist_training_run(
    fs,
    run_record: dict,
) -> None:
    """Persist run metadata and Hudi time-travel references in Hopsworks."""
    run_group = fs.get_or_create_feature_group(
        name=TRAINING_RUN_GROUP_NAME,
        version=TRAINING_RUN_GROUP_VERSION,
        description=(
            "AgentWeather training-run metadata, source Feature Group "
            "versions, Hudi snapshot references, split policy and data readiness."
        ),
        primary_key=["run_id"],
        event_time="created_at",
        online_enabled=False,
        time_travel_format="DELTA",
        stream=False,
        statistics_config=False,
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

    The two Feature Groups have independent Hudi timelines, so the run record
    stores a separate wall-clock time for each. Falling back to their latest
    state is deliberately not allowed: it would break reproducibility.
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
            "Could not read the recorded processed-feature Hudi snapshot. "
            "The run may be outside Hopsworks' active time-travel retention. "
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
            "Could not read the recorded training-target Hudi snapshot. "
            "The run may be outside Hopsworks' active time-travel retention. "
            "No fallback to the latest data was attempted."
        ) from exc

    if features is None or features.empty:
        raise RuntimeError("The selected Hopsworks feature snapshot is empty.")
    if targets is None or targets.empty:
        raise RuntimeError("The selected Hopsworks target snapshot is empty.")

    return features, targets


