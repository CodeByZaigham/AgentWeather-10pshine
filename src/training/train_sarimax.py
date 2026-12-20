"""Train SARIMAX candidates with rolling-origin 24-hour evaluation."""

from __future__ import annotations

import logging

import numpy as np

from src.training.model_common import (
    TrainingContext,
    MIN_COMPARABLE_VALIDATION_ROWS,
    get_comparable_split,
    validate_prediction_array,
    evaluate_predictions,
    get_actual_values,
    get_target_splits,
    primary_validation_score,
    source_columns_for_target,
)
from src.training.model_inference import (
    build_hourly_source_series,
    fit_sarimax_component,
    rolling_sarimax_predictions,
)

logger = logging.getLogger(__name__)

SARIMAX_ORDER = (1, 0, 1)
SARIMAX_SEASONAL_ORDER = (1, 0, 0, 24)
SARIMAX_MAXITER = 100


def train_target(context: TrainingContext, target: str) -> dict:
    """Fit univariate SARIMAX component(s) and score rolling validation origins."""
    splits = get_target_splits(context, target)
    train_df = splits["train"].sort_values("timestamp").reset_index(drop=True)
    validation_df = get_comparable_split(
        target, splits["validation"]
    ).sort_values("timestamp").reset_index(drop=True)
    if len(validation_df) < MIN_COMPARABLE_VALIDATION_ROWS:
        raise ValueError(
            f"Only {len(validation_df)} comparable validation rows are available for "
            f"{target}; at least {MIN_COMPARABLE_VALIDATION_ROWS} are required "
            "to compare fairly with the persistence baseline."
        )
    training_end = pd_timestamp(train_df["target_timestamp"].max())
    source_columns = source_columns_for_target(target)

    results = []
    series_list = []
    convergence = []
    for source_column in source_columns:
        result, series, _, converged = fit_sarimax_component(
            context.joined_data,
            source_column,
            training_end,
            order=SARIMAX_ORDER,
            seasonal_order=SARIMAX_SEASONAL_ORDER,
            maxiter=SARIMAX_MAXITER,
        )
        results.append(result)
        series_list.append(series)
        convergence.append(converged)

    predictions = rolling_sarimax_predictions(
        results=results,
        source_columns=source_columns,
        series_list=series_list,
        training_end_timestamp=training_end,
        split_df=validation_df,
        horizon_hours=24,
    )
    actual = get_actual_values(target, validation_df)
    predictions = validate_prediction_array(
        target, predictions, len(validation_df), model_label="SARIMAX"
    )
    validation_metrics = evaluate_predictions(target, actual, predictions)
    score = primary_validation_score(target, validation_metrics)

    # SARIMAX is fitted on the chronological training history. Its in-sample
    # one-step fitted values are not a like-for-like 24-hour training metric,
    # so we deliberately do not report them as 24-hour training performance.
    model_bundle = {
        "results": results,
        "source_columns": source_columns,
        "series": series_list,
        "training_end_timestamp": training_end.isoformat(),
    }

    logger.info(
        "SARIMAX | %s | validation primary score: %.5f | converged=%s",
        target,
        score,
        all(convergence),
    )
    return {
        "target": target,
        "algorithm": "sarimax",
        "model_family": "statistical",
        "artifact_type": "sarimax",
        "model_bundle": model_bundle,
        "feature_columns": [],
        "train_metrics": {},
        "validation_metrics": validation_metrics,
        "validation_primary_score": score,
        "validation_predictions": predictions,
        "validation_actual": actual,
        "train_n_samples": int(len(train_df)),
        "validation_n_samples": int(len(validation_df)),
        "model_parameters": {
            "order": list(SARIMAX_ORDER),
            "seasonal_order": list(SARIMAX_SEASONAL_ORDER),
            "maxiter": SARIMAX_MAXITER,
            "converged": all(convergence),
            "rolling_origin_horizon_hours": 24,
        },
        "training_qualified": bool(all(convergence)),
        "predict_split": lambda split_df: rolling_sarimax_predictions(
            results=results,
            source_columns=source_columns,
            series_list=series_list,
            training_end_timestamp=training_end,
            split_df=split_df,
            horizon_hours=24,
        ),
    }


def pd_timestamp(value):
    import pandas as pd

    return pd.to_datetime(value, utc=True)
