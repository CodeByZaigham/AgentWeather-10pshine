"""Shared data loading, preprocessing and scoring for AgentWeather models.

All production training data is read from Hopsworks. Local temporary paths are
used only when uploading a model artifact to the Hopsworks Model Registry.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.preprocessing.target_engineering import TARGET_MAPPING
from src.training.metrics import circular_direction_metrics, regression_metrics
from src.training.training_data import (
    SINGLE_TARGETS,
    WIND_DIRECTION_TARGETS,
    build_training_datasets,
)
from src.training.training_store import (
    BASELINE_METRICS_GROUP_NAME,
    BASELINE_METRICS_GROUP_VERSION,
    get_feature_store,
    load_training_frame,
    load_training_run,
)

logger = logging.getLogger(__name__)

WIND_SOURCE_COLUMNS = ["wind_sine", "wind_cosine"]
LOOKBACK_HOURS = 24


@dataclass
class TrainingContext:
    project: Any
    feature_store: Any
    model_registry: Any
    run_record: dict
    run_id: str
    joined_data: pd.DataFrame
    feature_columns: list[str]
    datasets: dict[str, dict[str, pd.DataFrame]]
    target_metadata: dict[str, dict]
    baseline_metrics: pd.DataFrame
    latest_observation_timestamp: pd.Timestamp


def _read_baseline_metrics(fs, run_id: str) -> pd.DataFrame:
    group = fs.get_feature_group(
        name=BASELINE_METRICS_GROUP_NAME,
        version=BASELINE_METRICS_GROUP_VERSION,
    )
    result = group.read()
    if result is None or result.empty:
        raise RuntimeError(
            "The persistence baseline Feature Group is empty. Run "
            "`python -m src.training.baseline` before model training."
        )

    result = result.copy()
    result["run_id"] = result["run_id"].astype(str)
    result = result.loc[
        (result["run_id"] == str(run_id))
        & (result["split"].astype(str) == "validation")
    ].copy()
    if result.empty:
        raise RuntimeError(
            f"No validation baseline metrics were found for training run {run_id}. "
            "Run the baseline evaluation for this exact run before training models."
        )
    if result.duplicated(subset=["target", "split"]).any():
        raise ValueError("Duplicate validation baseline metric rows were found.")
    return result


def load_training_context(run_id: str | None = None) -> TrainingContext:
    """Load and integrity-check one Hopsworks-backed training run."""
    from src.feature_store.hopsworks_client import get_hopsworks_project

    project = get_hopsworks_project()
    fs = project.get_feature_store()
    mr = project.get_model_registry()

    run_record = load_training_run(fs, run_id=run_id)
    selected_run_id = str(run_record["run_id"])
    joined_data, feature_columns = load_training_frame(
        fs,
        run_record,
        expected_city=str(run_record.get("city", "Karachi")),
        horizon_hours=int(run_record.get("horizon_hours", 24)),
    )

    latest_timestamp = pd.to_datetime(
        run_record["feature_timestamp_end"], utc=True, errors="raise"
    )
    datasets, metadata = build_training_datasets(
        joined_data=joined_data,
        feature_columns=feature_columns,
        latest_observation_timestamp=latest_timestamp,
        horizon_hours=int(run_record.get("horizon_hours", 24)),
    )
    baselines = _read_baseline_metrics(fs, selected_run_id)

    logger.info(
        "Loaded training run %s: %s feature columns, %s joined rows.",
        selected_run_id,
        len(feature_columns),
        len(joined_data),
    )
    return TrainingContext(
        project=project,
        feature_store=fs,
        model_registry=mr,
        run_record=run_record,
        run_id=selected_run_id,
        joined_data=joined_data,
        feature_columns=list(feature_columns),
        datasets=datasets,
        target_metadata=metadata,
        baseline_metrics=baselines,
        latest_observation_timestamp=latest_timestamp,
    )


def get_target_names() -> list[str]:
    return [*SINGLE_TARGETS.keys(), "wind_direction"]


def target_is_eligible(context: TrainingContext, target: str) -> bool:
    info = context.target_metadata.get(target, {})
    return bool(info.get("eligible_for_model_training", False))


def get_target_splits(
    context: TrainingContext,
    target: str,
) -> dict[str, pd.DataFrame]:
    if target not in context.datasets:
        raise KeyError(f"Unknown AgentWeather target: {target}")
    if not target_is_eligible(context, target):
        info = context.target_metadata.get(target, {})
        raise ValueError(
            f"Target '{target}' is not eligible for model training: "
            f"{info.get('eligibility_reason') or 'sample-count gate not met'}"
        )
    splits = context.datasets[target]
    for split_name in ("train", "validation", "test"):
        if splits[split_name].empty:
            raise ValueError(f"Target '{target}' has an empty {split_name} split.")
    return splits


def get_baseline_validation_score(
    context: TrainingContext,
    target: str,
) -> tuple[float, dict]:
    rows = context.baseline_metrics.loc[
        context.baseline_metrics["target"].astype(str) == target
    ]
    if rows.empty:
        raise RuntimeError(
            f"No persistence validation baseline exists for target '{target}'."
        )
    row = rows.iloc[-1]
    score = pd.to_numeric(pd.Series([row.get("rmse")]), errors="coerce").iloc[0]
    if not np.isfinite(score):
        raise ValueError(
            f"Persistence validation RMSE for '{target}' is not finite; "
            "model promotion cannot be evaluated."
        )
    return float(score), row.to_dict()


def target_arrays(
    target: str,
    split_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Return actual labels and predictions in the target's native output space."""
    if target == "wind_direction":
        y = split_df[["target_sin", "target_cos"]].to_numpy(dtype=float)
        return y, y
    y = pd.to_numeric(split_df["target_value"], errors="coerce").to_numpy(dtype=float)
    return y.reshape(-1, 1), y.reshape(-1, 1)


def evaluate_predictions(
    target: str,
    actual,
    predicted,
) -> dict[str, float | int | None]:
    """Calculate consistent scalar or circular target metrics."""
    if target == "wind_direction":
        values = np.asarray(actual, dtype=float)
        forecasts = np.asarray(predicted, dtype=float)
        result = circular_direction_metrics(
            true_sin=values[:, 0],
            true_cos=values[:, 1],
            predicted_sin=forecasts[:, 0],
            predicted_cos=forecasts[:, 1],
        )
        return {
            **result,
            # Use circular errors as the primary RMSE/MAE fields so reporting
            # and promotion always compare the same units (degrees).
            "rmse": result["circular_rmse_degrees"],
            "mae": result["circular_mae_degrees"],
            "r2": None,
        }

    result = regression_metrics(
        np.asarray(actual).reshape(-1),
        np.asarray(predicted).reshape(-1),
    )
    return result


def primary_validation_score(target: str, metrics: dict) -> float:
    key = "circular_rmse_degrees" if target == "wind_direction" else "rmse"
    score = metrics.get(key)
    if score is None or not np.isfinite(float(score)):
        raise ValueError(
            f"Validation primary score '{key}' for '{target}' is not finite."
        )
    return float(score)


def select_usable_features(
    train_df: pd.DataFrame,
    feature_columns: list[str],
) -> list[str]:
    """Drop columns entirely missing in this target's training split only."""
    usable: list[str] = []
    for column in feature_columns:
        values = pd.to_numeric(train_df[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        if values.notna().any():
            usable.append(column)
    if not usable:
        raise ValueError("No model features contain finite training values.")
    return usable


def feature_matrix(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    values = df[columns].copy()
    for column in columns:
        values[column] = pd.to_numeric(values[column], errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan)



MIN_COMPARABLE_VALIDATION_ROWS = 100


def get_comparable_split(target: str, split_df: pd.DataFrame) -> pd.DataFrame:
    """Return rows on which both the model and persistence baseline can be scored.

    Models may train on every valid target label. Validation/test model scores,
    however, must use the same rows as the persistence baseline or promotion
    comparisons would be statistically unfair when the current observation is
    missing.
    """
    frame = split_df.copy()
    if target == "wind_direction":
        required = [
            "target_sin", "target_cos", "baseline_sin", "baseline_cos"
        ]
        missing = set(required) - set(frame.columns)
        if missing:
            raise ValueError(
                f"Wind-direction comparison is missing columns: {sorted(missing)}"
            )
        values = frame[required].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(values).all(axis=1)
        actual_norm = np.hypot(values[:, 0], values[:, 1])
        baseline_norm = np.hypot(values[:, 2], values[:, 3])
        mask = finite & (actual_norm > 1e-8) & (baseline_norm > 1e-8)
    else:
        required = ["target_value", "baseline_value"]
        missing = set(required) - set(frame.columns)
        if missing:
            raise ValueError(
                f"Target '{target}' comparison is missing columns: {sorted(missing)}"
            )
        values = frame[required].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(values).all(axis=1)
    return frame.loc[mask].reset_index(drop=True)


def validate_prediction_array(
    target: str,
    predictions,
    expected_rows: int,
    *,
    model_label: str = "model",
) -> np.ndarray:
    """Reject invalid predictions so every model is scored on identical rows."""
    values = np.asarray(predictions, dtype=float)
    expected_columns = 2 if target == "wind_direction" else 1
    if values.ndim == 1 and expected_columns == 1:
        values = values.reshape(-1, 1)
    if values.shape != (expected_rows, expected_columns):
        raise ValueError(
            f"{model_label} returned shape {values.shape} for target '{target}'; "
            f"expected ({expected_rows}, {expected_columns})."
        )
    if not np.isfinite(values).all():
        raise ValueError(
            f"{model_label} produced non-finite predictions for '{target}'."
        )
    if target == "wind_direction":
        norms = np.hypot(values[:, 0], values[:, 1])
        if np.any(norms <= 1e-8):
            raise ValueError(
                f"{model_label} produced zero-length wind vectors; direction is undefined."
            )
    return values

def get_actual_values(target: str, split_df: pd.DataFrame) -> np.ndarray:
    if target == "wind_direction":
        return split_df[["target_sin", "target_cos"]].to_numpy(dtype=float)
    return pd.to_numeric(
        split_df["target_value"], errors="coerce"
    ).to_numpy(dtype=float).reshape(-1, 1)


def source_columns_for_target(target: str) -> list[str]:
    if target == "wind_direction":
        return ["wind_sine", "wind_cosine"]
    target_column = SINGLE_TARGETS[target]
    return [TARGET_MAPPING[target_column]]
