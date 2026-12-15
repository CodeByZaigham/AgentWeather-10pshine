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


def _finite_label_mask(
    df: pd.DataFrame,
    label_columns: list[str],
) -> pd.Series:
    values = df[label_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )
    finite = np.isfinite(
        values.to_numpy(dtype=float, na_value=np.nan)
    ).all(axis=1)
    return pd.Series(finite, index=df.index)


def _split_target_dataset(
    dataset: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Create chronological splits with a 24-hour embargo at each boundary.

    The 70/15/15 boundaries are first selected by chronological row order.
    The validation and test forecast origins then start 24 hours after their
    nominal boundaries. This ensures labels from the preceding split have
    become observable before evaluation starts in the next split.

    The embargo is time-based rather than a fixed row count, so it also works
    when target availability is sparse (for example, AQI).
    """
    dataset = dataset.sort_values("target_timestamp").reset_index(drop=True)
    row_count = len(dataset)

    if row_count < 3:
        empty = dataset.iloc[0:0].copy()
        return (
            {
                "train": empty,
                "validation": empty,
                "test": empty,
            },
            {
                "split_status": "insufficient_labeled_rows",
                "train_cutoff": None,
                "validation_cutoff": None,
                "purge_gap_hours": HORIZON_HOURS,
                "purged_validation_rows": 0,
                "purged_test_rows": 0,
            },
        )

    # Integer arithmetic avoids floating-point rounding (for example,
    # floor(1440 * 0.70) can become 1007 on some runtimes).
    train_end = (row_count * 70) // 100
    validation_end = (row_count * 85) // 100

    # Guarantee at least one row in each nominal partition for small datasets.
    train_end = max(1, min(train_end, row_count - 2))
    validation_end = max(train_end + 1, min(validation_end, row_count - 1))

    nominal_train = dataset.iloc[:train_end].copy()
    nominal_validation = dataset.iloc[train_end:validation_end].copy()
    nominal_test = dataset.iloc[validation_end:].copy()

    validation_boundary = nominal_validation["timestamp"].min()
    test_boundary = nominal_test["timestamp"].min()

    validation_start = validation_boundary + pd.Timedelta(hours=HORIZON_HOURS)
    test_start = test_boundary + pd.Timedelta(hours=HORIZON_HOURS)

    # Keep validation examples only after the training labels are observable.
    validation_mask = (
        (dataset["timestamp"] >= validation_start)
        & (dataset["timestamp"] < test_boundary)
    )
    validation = dataset.loc[validation_mask].copy()

    # Keep test examples only after the validation labels are observable.
    test = dataset.loc[dataset["timestamp"] >= test_start].copy()

    splits = {
        "train": nominal_train,
        "validation": validation,
        "test": test,
    }

    split_metadata = {
        "split_status": "created_with_24h_embargo",
        "train_cutoff": (
            splits["train"]["target_timestamp"].max().isoformat()
            if not splits["train"].empty else None
        ),
        "validation_cutoff": (
            splits["validation"]["target_timestamp"].max().isoformat()
            if not splits["validation"].empty else None
        ),
        "validation_boundary_origin": validation_boundary.isoformat(),
        "validation_first_origin_after_embargo": validation_start.isoformat(),
        "test_boundary_origin": test_boundary.isoformat(),
        "test_first_origin_after_embargo": test_start.isoformat(),
        "purge_gap_hours": HORIZON_HOURS,
        "purged_validation_rows": len(nominal_validation) - len(validation),
        "purged_test_rows": len(nominal_test) - len(test),
    }

    return splits, split_metadata


def _build_single_target_dataset(
    targeted: pd.DataFrame,
    target_column: str,
    feature_columns: list[str],
    latest_observation_timestamp: pd.Timestamp,
) -> tuple[dict[str, pd.DataFrame], dict]:
    source_column = TARGET_MAPPING[target_column]

    historical_mask = (
        targeted["target_timestamp"]
        <= latest_observation_timestamp
    )
    label_mask = _finite_label_mask(
        targeted,
        [target_column],
    )

    rows = targeted.loc[
        historical_mask & label_mask
    ].copy()

    output_columns = [
        "city",
        "timestamp",
        "target_timestamp",
        *feature_columns,
        target_column,
    ]

    dataset = rows[output_columns].copy().rename(
        columns={target_column: "target_value"}
    )
    dataset["baseline_value"] = rows[source_column]

    splits, split_metadata = _split_target_dataset(dataset)

    baseline_count = int(dataset["baseline_value"].notna().sum())
    eligibility = (
        len(splits["train"]) >= MIN_TRAINING_ROWS
        and len(splits["validation"]) >= MIN_VALIDATION_ROWS
        and len(splits["test"]) >= MIN_TEST_ROWS
    )

    reason = None
    if not eligibility:
        reason = (
            "Does not meet the initial sample-count gate: requires at least "
            f"{MIN_TRAINING_ROWS} train, {MIN_VALIDATION_ROWS} validation, "
            f"and {MIN_TEST_ROWS} test rows."
        )

    metadata = {
        "target_columns": [target_column],
        "source_columns": [source_column],
        "labeled_rows": len(dataset),
        "baseline_available_rows": baseline_count,
        "train_rows": len(splits["train"]),
        "validation_rows": len(splits["validation"]),
        "test_rows": len(splits["test"]),
        "eligible_for_model_training": bool(eligibility),
        "eligibility_reason": reason,
        **split_metadata,
    }

    return splits, metadata


def _build_wind_direction_dataset(
    targeted: pd.DataFrame,
    feature_columns: list[str],
    latest_observation_timestamp: pd.Timestamp,
) -> tuple[dict[str, pd.DataFrame], dict]:
    historical_mask = (
        targeted["target_timestamp"]
        <= latest_observation_timestamp
    )
    label_mask = _finite_label_mask(
        targeted,
        WIND_DIRECTION_TARGETS,
    )

    rows = targeted.loc[
        historical_mask & label_mask
    ].copy()

    output_columns = [
        "city",
        "timestamp",
        "target_timestamp",
        *feature_columns,
        *WIND_DIRECTION_TARGETS,
    ]

    dataset = rows[output_columns].copy().rename(
        columns={
            "target_wind_sin": "target_sin",
            "target_wind_cos": "target_cos",
        }
    )
    dataset["baseline_sin"] = rows["wind_sine"]
    dataset["baseline_cos"] = rows["wind_cosine"]

    splits, split_metadata = _split_target_dataset(dataset)

    baseline_count = int(
        dataset[["baseline_sin", "baseline_cos"]]
        .notna()
        .all(axis=1)
        .sum()
    )

    eligibility = (
        len(splits["train"]) >= MIN_TRAINING_ROWS
        and len(splits["validation"]) >= MIN_VALIDATION_ROWS
        and len(splits["test"]) >= MIN_TEST_ROWS
    )

    reason = None
    if not eligibility:
        reason = (
            "Does not meet the initial sample-count gate: requires at least "
            f"{MIN_TRAINING_ROWS} train, {MIN_VALIDATION_ROWS} validation, "
            f"and {MIN_TEST_ROWS} test rows."
        )

    metadata = {
        "target_columns": WIND_DIRECTION_TARGETS,
        "source_columns": WIND_DIRECTION_BASELINES,
        "labeled_rows": len(dataset),
        "baseline_available_rows": baseline_count,
        "train_rows": len(splits["train"]),
        "validation_rows": len(splits["validation"]),
        "test_rows": len(splits["test"]),
        "eligible_for_model_training": bool(eligibility),
        "eligibility_reason": reason,
        "evaluation_metric": "circular_angular_error_degrees",
        **split_metadata,
    }

    return splits, metadata


def _save_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(
            path,
            index=False,
            engine="pyarrow",
            compression="snappy",
        )
    except ImportError as exc:
        raise ImportError(
            "Parquet snapshots require pyarrow. Install it with: pip install pyarrow"
        ) from exc


def _write_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(data, indent=2, default=str),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def run_preparation() -> Path:
    fs, raw_features = read_processed_features()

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

    # Labels whose target time is later than the latest available observation
    # belong to the forecast window. A continuous hourly series must produce
    # exactly 24 such rows for this project design.
    forecast_mask = (
        targeted["target_timestamp"]
        > latest_observation_timestamp
    )
    forecast_inputs = targeted.loc[forecast_mask].copy()

    if len(forecast_inputs) != HORIZON_HOURS:
        raise ValueError(
            "Expected exactly 24 newest forecast-only input rows, but found "
            f"{len(forecast_inputs)}. Check the hourly feature timeline."
        )

    forecast_columns = [
        "city",
        "timestamp",
        "target_timestamp",
        *feature_columns,
    ]
    forecast_inputs = forecast_inputs[forecast_columns].copy().rename(
        columns={"target_timestamp": "forecast_timestamp"}
    )

    snapshot_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    snapshot_dir = SNAPSHOT_ROOT / snapshot_id
    datasets_dir = snapshot_dir / "datasets"

    # Persist labels in Hopsworks, separate from the processed feature group.
    persist_targets_to_feature_store(fs, targeted)

    # Save the exact source + target snapshot used by this preparation run.
    _save_parquet(
        targeted,
        snapshot_dir / "target_snapshot.parquet",
    )
    _save_parquet(
        forecast_inputs,
        snapshot_dir / "forecast_inputs.parquet",
    )

    target_metadata = {}

    for target_name, target_column in SINGLE_TARGETS.items():
        splits, metadata = _build_single_target_dataset(
            targeted=targeted,
            target_column=target_column,
            feature_columns=feature_columns,
            latest_observation_timestamp=latest_observation_timestamp,
        )

        target_dir = datasets_dir / target_name
        for split_name, split_df in splits.items():
            _save_parquet(
                split_df,
                target_dir / f"{split_name}.parquet",
            )

        target_metadata[target_name] = metadata

    wind_splits, wind_metadata = _build_wind_direction_dataset(
        targeted=targeted,
        feature_columns=feature_columns,
        latest_observation_timestamp=latest_observation_timestamp,
    )

    wind_dir = datasets_dir / "wind_direction"
    for split_name, split_df in wind_splits.items():
        _save_parquet(
            split_df,
            wind_dir / f"{split_name}.parquet",
        )

    target_metadata["wind_direction"] = wind_metadata

    metadata = {
        "snapshot_id": snapshot_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "city": EXPECTED_CITY,
        "source_feature_group": FEATURE_GROUP_NAME,
        "source_feature_group_version": FEATURE_GROUP_VERSION,
        "target_feature_group": TARGET_GROUP_NAME,
        "target_feature_group_version": TARGET_GROUP_VERSION,
        "forecast_horizon_hours": HORIZON_HOURS,
        "forecast_strategy": (
            "Fixed 24-hour lead: each feature row at time t is paired with "
            "the observed target at t+24h. The newest 24 feature rows map to "
            "the next 24 forecast timestamps."
        ),
        "source_rows": len(targeted),
        "feature_timestamp_start": targeted["timestamp"].min().isoformat(),
        "feature_timestamp_end": latest_observation_timestamp.isoformat(),
        "forecast_only_rows": len(forecast_inputs),
        "forecast_timestamp_start": forecast_inputs["forecast_timestamp"].min().isoformat(),
        "forecast_timestamp_end": forecast_inputs["forecast_timestamp"].max().isoformat(),
        "feature_columns": feature_columns,
        "target_mapping": TARGET_MAPPING,
        "missing_value_policy": {
            "target_labels": "Never impute. Rows with missing labels are excluded from that target dataset only.",
            "input_features": "Preserve missing values in snapshots. Fit imputation transformers on training data only inside each model pipeline.",
            "rain_probability": "Missing targets remain missing; never replace them with zero.",
            "aqi": "Sparse AQI labels are retained, but the training eligibility gate prevents premature model training.",
        },
        "split_policy": {
            "method": "chronological per target based on target_timestamp",
            "train_ratio": 0.70,
            "validation_ratio": 0.15,
            "test_ratio": 0.15,
            "shuffle": False,
            "purge_gap_hours": HORIZON_HOURS,
            "purge_rule": (
                "Reserve the first 24 hours of forecast origins after each split boundary "
                "so labels from the preceding split are observable before evaluation starts."
            ),
            "ratios_apply_before_purge": True,
        },
        "minimum_rows_for_training_eligibility": {
            "train": MIN_TRAINING_ROWS,
            "validation": MIN_VALIDATION_ROWS,
            "test": MIN_TEST_ROWS,
        },
        "targets": target_metadata,
    }

    _write_json(metadata, snapshot_dir / "metadata.json")

    latest_pointer = {
        "snapshot_id": snapshot_id,
        "metadata_path": str(snapshot_dir / "metadata.json").replace("\\", "/"),
    }
    _write_json(latest_pointer, SNAPSHOT_ROOT.parent / "latest_snapshot.json")

    logger.info("Training snapshot saved to %s", snapshot_dir)
    logger.info("Forecast-only rows prepared: %s", len(forecast_inputs))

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

    return snapshot_dir


def main():
    parser = argparse.ArgumentParser(
        description="Prepare reproducible AgentWeather training datasets."
    )
    parser.parse_args()

    run_preparation()


if __name__ == "__main__":
    main()
