"""Shared in-memory dataset construction for AgentWeather training runs.

This module contains no local-file I/O. It converts a joined Hopsworks feature
and target snapshot into target-specific chronological splits. The same
functions are used by preparation, baseline evaluation, and later model
training scripts so all models use identical split boundaries.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing.target_engineering import TARGET_MAPPING

HORIZON_HOURS = 24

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
SPLIT_NAMES = ("train", "validation", "test")


def _finite_label_mask(
    df: pd.DataFrame,
    label_columns: list[str],
) -> pd.Series:
    """Return rows where every requested label is a finite number."""
    missing = set(label_columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing target label columns: {sorted(missing)}")

    values = df[label_columns].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(values.to_numpy(dtype=float, na_value=np.nan)).all(axis=1)
    return pd.Series(finite, index=df.index)


def split_target_dataset(
    dataset: pd.DataFrame,
    horizon_hours: int = HORIZON_HOURS,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Create chronological 70/15/15 splits with a horizon-sized time embargo.

    The nominal boundaries are selected by chronological row order. The
    validation and test forecast origins are then shifted forward by the
    forecast horizon. The embargo is time-based, not a fixed number of rows,
    so it remains meaningful for sparse targets such as AQI.
    """
    if horizon_hours <= 0:
        raise ValueError("horizon_hours must be a positive integer.")

    required = {"timestamp", "target_timestamp"}
    missing = required - set(dataset.columns)
    if missing:
        raise ValueError(
            f"Cannot split dataset; missing columns: {sorted(missing)}"
        )

    ordered = dataset.sort_values("target_timestamp").reset_index(drop=True)
    row_count = len(ordered)

    if row_count < 3:
        empty = ordered.iloc[0:0].copy()
        return (
            {name: empty.copy() for name in SPLIT_NAMES},
            {
                "split_status": "insufficient_labeled_rows",
                "train_cutoff": None,
                "validation_cutoff": None,
                "validation_boundary_origin": None,
                "validation_first_origin_after_embargo": None,
                "test_boundary_origin": None,
                "test_first_origin_after_embargo": None,
                "purge_gap_hours": horizon_hours,
                "purged_validation_rows": 0,
                "purged_test_rows": 0,
            },
        )

    train_end = int(np.floor(row_count * 0.70))
    validation_end = int(np.floor(row_count * 0.85))
    train_end = max(1, min(train_end, row_count - 2))
    validation_end = max(train_end + 1, min(validation_end, row_count - 1))

    nominal_train = ordered.iloc[:train_end].copy()
    nominal_validation = ordered.iloc[train_end:validation_end].copy()
    nominal_test = ordered.iloc[validation_end:].copy()

    validation_boundary = nominal_validation["timestamp"].min()
    test_boundary = nominal_test["timestamp"].min()

    validation_start = validation_boundary + pd.Timedelta(hours=horizon_hours)
    test_start = test_boundary + pd.Timedelta(hours=horizon_hours)

    # A validation origin is admitted only after the last training label
    # could have become observable.
    validation_mask = (
        (ordered["timestamp"] >= validation_start)
        & (ordered["timestamp"] < test_boundary)
    )
    validation = ordered.loc[validation_mask].copy()

    # Likewise, test origins begin only after validation labels have matured.
    test = ordered.loc[ordered["timestamp"] >= test_start].copy()

    splits = {
        "train": nominal_train,
        "validation": validation,
        "test": test,
    }

    split_metadata = {
        "split_status": "created_with_horizon_embargo",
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
        "purge_gap_hours": horizon_hours,
        "purged_validation_rows": len(nominal_validation) - len(validation),
        "purged_test_rows": len(nominal_test) - len(test),
    }
    return splits, split_metadata


def _eligibility_metadata(
    splits: dict[str, pd.DataFrame],
    labeled_rows: int,
    baseline_available_rows: int,
) -> dict:
    eligible = (
        len(splits["train"]) >= MIN_TRAINING_ROWS
        and len(splits["validation"]) >= MIN_VALIDATION_ROWS
        and len(splits["test"]) >= MIN_TEST_ROWS
    )
    reason = None
    if not eligible:
        reason = (
            "Does not meet the initial sample-count gate: requires at least "
            f"{MIN_TRAINING_ROWS} train, {MIN_VALIDATION_ROWS} validation, "
            f"and {MIN_TEST_ROWS} test rows."
        )

    return {
        "labeled_rows": int(labeled_rows),
        "baseline_available_rows": int(baseline_available_rows),
        "train_rows": int(len(splits["train"])),
        "validation_rows": int(len(splits["validation"])),
        "test_rows": int(len(splits["test"])),
        "eligible_for_model_training": bool(eligible),
        "eligibility_reason": reason,
    }


def _build_single_target_dataset(
    joined_data: pd.DataFrame,
    target_column: str,
    feature_columns: list[str],
    latest_observation_timestamp: pd.Timestamp,
) -> tuple[dict[str, pd.DataFrame], dict]:
    source_column = TARGET_MAPPING[target_column]

    historical_mask = (
        joined_data["target_timestamp"] <= latest_observation_timestamp
    )
    label_mask = _finite_label_mask(joined_data, [target_column])
    rows = joined_data.loc[historical_mask & label_mask].copy()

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
    dataset["baseline_value"] = pd.to_numeric(
        rows[source_column], errors="coerce"
    )

    splits, split_metadata = split_target_dataset(dataset)
    baseline_count = int(np.isfinite(dataset["baseline_value"]).sum())
    metadata = {
        "target_columns": [target_column],
        "source_columns": [source_column],
        **_eligibility_metadata(splits, len(dataset), baseline_count),
        **split_metadata,
    }
    return splits, metadata


def _build_wind_direction_dataset(
    joined_data: pd.DataFrame,
    feature_columns: list[str],
    latest_observation_timestamp: pd.Timestamp,
) -> tuple[dict[str, pd.DataFrame], dict]:
    historical_mask = (
        joined_data["target_timestamp"] <= latest_observation_timestamp
    )
    label_mask = _finite_label_mask(joined_data, WIND_DIRECTION_TARGETS)
    rows = joined_data.loc[historical_mask & label_mask].copy()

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
    dataset["baseline_sin"] = pd.to_numeric(
        rows["wind_sine"], errors="coerce"
    )
    dataset["baseline_cos"] = pd.to_numeric(
        rows["wind_cosine"], errors="coerce"
    )

    splits, split_metadata = split_target_dataset(dataset)
    baseline_available = int(
        np.isfinite(dataset[["baseline_sin", "baseline_cos"]].to_numpy(dtype=float))
        .all(axis=1)
        .sum()
    )
    metadata = {
        "target_columns": WIND_DIRECTION_TARGETS,
        "source_columns": WIND_DIRECTION_BASELINES,
        "evaluation_metric": "circular_angular_error_degrees",
        **_eligibility_metadata(splits, len(dataset), baseline_available),
        **split_metadata,
    }
    return splits, metadata


def build_training_datasets(
    joined_data: pd.DataFrame,
    feature_columns: list[str],
    latest_observation_timestamp: pd.Timestamp,
    horizon_hours: int = HORIZON_HOURS,
) -> tuple[dict[str, dict[str, pd.DataFrame]], dict[str, dict]]:
    """Build every target's train/validation/test datasets in memory.

    `joined_data` must contain engineered feature columns and the persisted
    target columns joined on (`city`, `timestamp`). No files are read or
    written. This is the shared dataset builder for baseline and model jobs.
    """
    if horizon_hours != HORIZON_HOURS:
        raise ValueError(
            f"This project currently requires a {HORIZON_HOURS}-hour horizon."
        )
    if joined_data.empty:
        raise ValueError("Joined feature and target data is empty.")

    required = {
        "city",
        "timestamp",
        "target_timestamp",
        *TARGET_MAPPING.keys(),
        *TARGET_MAPPING.values(),
    }
    missing = required - set(joined_data.columns)
    if missing:
        raise ValueError(
            "Joined training data is missing required columns: "
            f"{sorted(missing)}"
        )

    missing_features = set(feature_columns) - set(joined_data.columns)
    if missing_features:
        raise ValueError(
            f"Model feature columns are missing: {sorted(missing_features)}"
        )

    latest = pd.to_datetime(latest_observation_timestamp, utc=True)
    datasets: dict[str, dict[str, pd.DataFrame]] = {}
    metadata: dict[str, dict] = {}

    for target_name, target_column in SINGLE_TARGETS.items():
        splits, target_info = _build_single_target_dataset(
            joined_data=joined_data,
            target_column=target_column,
            feature_columns=feature_columns,
            latest_observation_timestamp=latest,
        )
        datasets[target_name] = splits
        metadata[target_name] = target_info

    wind_splits, wind_info = _build_wind_direction_dataset(
        joined_data=joined_data,
        feature_columns=feature_columns,
        latest_observation_timestamp=latest,
    )
    datasets["wind_direction"] = wind_splits
    metadata["wind_direction"] = wind_info

    return datasets, metadata
