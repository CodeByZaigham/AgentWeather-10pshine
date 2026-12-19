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


