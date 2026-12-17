"""Evaluate the 24-hour persistence baseline using Hopsworks as the source."""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.training.metrics import (
    circular_direction_metrics,
    regression_metrics,
)
from src.training.training_data import (
    SINGLE_TARGETS,
    SPLIT_NAMES,
    build_training_datasets,
)
from src.training.training_store import (
    get_feature_store,
    load_training_frame,
    load_training_run,
    persist_baseline_metrics,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _empty_metric_record() -> dict:
    return {
        "n_samples": 0,
        "rmse": np.nan,
        "mae": np.nan,
        "r2": np.nan,
        "sin_rmse": np.nan,
        "sin_mae": np.nan,
        "sin_r2": np.nan,
        "cos_rmse": np.nan,
        "cos_mae": np.nan,
        "cos_r2": np.nan,
        "circular_mae_degrees": np.nan,
        "circular_rmse_degrees": np.nan,
    }


def _evaluate_scalar_target(
    dataset: pd.DataFrame,
) -> dict:
    """Evaluate current observation as the naive prediction for t+24h."""
    if not {"target_value", "baseline_value"}.issubset(dataset.columns):
        raise ValueError(
            "Scalar target split must contain target_value and baseline_value."
        )

    metrics = regression_metrics(
        dataset["target_value"],
        dataset["baseline_value"],
    )
    record = _empty_metric_record()
    record.update(metrics)
    return record


def _evaluate_wind_direction(
    dataset: pd.DataFrame,
) -> dict:
    """Evaluate paired wind components using circular angular error."""
    required = {
        "target_sin",
        "target_cos",
        "baseline_sin",
        "baseline_cos",
    }
    missing = required - set(dataset.columns)
    if missing:
        raise ValueError(
            f"Wind-direction split is missing columns: {sorted(missing)}"
        )

    metrics = circular_direction_metrics(
        true_sin=dataset["target_sin"],
        true_cos=dataset["target_cos"],
        predicted_sin=dataset["baseline_sin"],
        predicted_cos=dataset["baseline_cos"],
    )
    record = _empty_metric_record()
    record.update(metrics)

    # For wind direction the generic RMSE/MAE columns represent angular error
    # in degrees. R² is not defined for the circular direction as a whole.
    record["rmse"] = metrics["circular_rmse_degrees"]
    record["mae"] = metrics["circular_mae_degrees"]
    record["r2"] = np.nan
    return record


def run_baseline_evaluation(
    run_id: str | None = None,
) -> pd.DataFrame:
    """Rebuild splits from Hopsworks snapshots, evaluate and persist metrics."""
    fs = get_feature_store()
    run_record = load_training_run(fs, run_id=run_id)
    selected_run_id = str(run_record["run_id"])

    logger.info("Evaluating persistence baseline for training run %s", selected_run_id)
    joined_data, feature_columns = load_training_frame(
        fs,
        run_record,
        expected_city=str(run_record.get("city", "Karachi")),
        horizon_hours=int(run_record.get("horizon_hours", 24)),
    )

    latest_observation_timestamp = pd.to_datetime(
        run_record["feature_timestamp_end"],
        utc=True,
    )
    datasets, rebuilt_metadata = build_training_datasets(
        joined_data=joined_data,
        feature_columns=feature_columns,
        latest_observation_timestamp=latest_observation_timestamp,
        horizon_hours=int(run_record.get("horizon_hours", 24)),
    )

    saved_metadata = run_record.get("target_metadata", {})
    if saved_metadata:
        # The persisted run metadata and reconstructed splits must describe the
        # same snapshot. A mismatch signals an inconsistent or changed source.
        for target_name, current in rebuilt_metadata.items():
            saved = saved_metadata.get(target_name)
            if saved and int(saved.get("labeled_rows", -1)) != int(current["labeled_rows"]):
                raise ValueError(
                    f"Target row count for '{target_name}' differs from the "
                    "persisted training-run metadata. Check the Delta snapshot "
                    "references and target Feature Group."
                )

    evaluated_at = datetime.now(timezone.utc)
    records = []

    for target_name in SINGLE_TARGETS:
        target_splits = datasets[target_name]
        target_info = rebuilt_metadata[target_name]
        for split_name in SPLIT_NAMES:
            metric_values = _evaluate_scalar_target(
                target_splits[split_name]
            )
            records.append(
                {
                    "run_id": selected_run_id,
                    "target": target_name,
                    "split": split_name,
                    "baseline_name": "24_hour_persistence",
                    **metric_values,
                    "eligible_for_model_training": bool(
                        target_info["eligible_for_model_training"]
                    ),
                    "evaluation_timestamp": evaluated_at,
                }
            )

    wind_info = rebuilt_metadata["wind_direction"]
    for split_name in SPLIT_NAMES:
        metric_values = _evaluate_wind_direction(
            datasets["wind_direction"][split_name]
        )
        records.append(
            {
                "run_id": selected_run_id,
                "target": "wind_direction",
                "split": split_name,
                "baseline_name": "24_hour_persistence",
                **metric_values,
                "eligible_for_model_training": bool(
                    wind_info["eligible_for_model_training"]
                ),
                "evaluation_timestamp": evaluated_at,
            }
        )

    results = pd.DataFrame(records)
    persist_baseline_metrics(fs, results)

    display_columns = [
        "target",
        "split",
        "n_samples",
        "rmse",
        "mae",
        "r2",
        "circular_mae_degrees",
        "circular_rmse_degrees",
        "eligible_for_model_training",
    ]
    logger.info(
        "\n%s",
        results[display_columns].to_string(index=False),
    )
    logger.info(
        "Baseline metrics for run %s have been saved to Hopsworks Feature Group "
        "'karachi_baseline_metrics'.",
        selected_run_id,
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate AgentWeather's 24-hour persistence baseline using "
            "Hopsworks Delta Feature Store snapshots."
        )
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Evaluate a specific Hopsworks training run (defaults to latest).",
    )
    args = parser.parse_args()
    run_baseline_evaluation(run_id=args.run_id)


if __name__ == "__main__":
    main()
