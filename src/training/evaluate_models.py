"""Train candidates, validate against persistence/current champion, and register.

Run:
    python -m src.training.evaluate_models
    python -m src.training.evaluate_models --run-id <training-run-id>
    python -m src.training.evaluate_models --families ridge random_forest

Model promotion is based only on the validation split. The test split is
queried only after a champion decision and is used for final reporting only.
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone

import numpy as np

from src.training.model_common import (
    TrainingContext,
    evaluate_predictions,
    get_actual_values,
    get_comparable_split,
    validate_prediction_array,
    get_baseline_validation_score,
    get_target_names,
    get_target_splits,
    load_training_context,
    primary_validation_score,
    target_is_eligible,
)
from src.training.model_inference import predict_registered_artifact
from src.training.register_models import (
    load_registered_artifact,
    model_registry_name,
    persist_model_evaluations,
    promote_model_champion,
    read_champion_record,
    register_candidate_model,
)
from src.training.train_lstm import train_target as train_lstm
from src.training.train_random_forest import train_target as train_random_forest
from src.training.train_ridge import train_target as train_ridge
from src.training.train_sarimax import train_target as train_sarimax

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

TRAINERS = {
    "ridge": train_ridge,
    "random_forest": train_random_forest,
    "sarimax": train_sarimax,
    "lstm": train_lstm,
}


def _metric_record(prefix: str, metrics: dict | None) -> dict:
    record = {}
    if not metrics:
        return record
    for key, value in metrics.items():
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(numeric):
            record[f"{prefix}_{key}"] = numeric
    return record


def _evaluate_existing_champion(
    context: TrainingContext,
    target: str,
) -> tuple[dict | None, str | None, dict | None, float | None]:
    """Re-score the existing champion on this run's validation data.

    Re-evaluating the previous model on the *same* validation window avoids
    comparing scores from different daily training snapshots.
    """
    champion = read_champion_record(context.feature_store, target)
    if champion is None:
        return None, None, None, None

    name = str(champion["model_registry_name"])
    version = int(champion["model_registry_version"])
    try:
        artifact_dir, metadata = load_registered_artifact(
            context.model_registry,
            name,
            version,
        )
        validation_df = get_comparable_split(
            target, context.datasets[target]["validation"]
        )
        predictions, _ = predict_registered_artifact(
            artifact_dir,
            context,
            target,
            "validation",
            split_df=validation_df,
        )
        predictions = validate_prediction_array(
            target, predictions, len(validation_df), model_label="existing champion"
        )
        actual = get_actual_values(target, validation_df)
        metrics = evaluate_predictions(target, actual, predictions)
        score = primary_validation_score(target, metrics)
        logger.info(
            "Existing champion | %s | %s v%s | current validation score %.5f",
            target,
            name,
            version,
            score,
        )
        return champion, artifact_dir, metadata, score
    except Exception as exc:
        logger.exception(
            "Could not re-evaluate the existing %s champion. New candidates will "
            "not replace it until a same-window comparison is possible: %s",
            target,
            exc,
        )
        return champion, None, None, None


def _candidate_evaluation_record(
    context: TrainingContext,
    candidate: dict,
    baseline_score: float,
    registry_name: str,
    registry_version: int,
    *,
    promoted: bool,
    promotion_reason: str,
) -> dict:
    record = {
        "run_id": context.run_id,
        "target": candidate["target"],
        "algorithm": candidate["algorithm"],
        "model_family": candidate["model_family"],
        "model_registry_name": registry_name,
        "model_registry_version": int(registry_version),
        "train_n_samples": int(candidate.get("train_n_samples", 0)),
        "validation_n_samples": int(candidate.get("validation_n_samples", 0)),
        "test_n_samples": 0,
        "validation_primary_score": float(candidate["validation_primary_score"]),
        "baseline_validation_primary_score": float(baseline_score),
        "beats_persistence": int(candidate["validation_primary_score"] < baseline_score),
        "promoted": int(promoted),
        "promotion_reason": promotion_reason,
        "status": "registered",
        "feature_data_hash": context.run_record.get("feature_data_hash", ""),
        "target_data_hash": context.run_record.get("target_data_hash", ""),
        "git_commit": context.run_record.get("git_commit", "unknown"),
        "evaluated_at": datetime.now(timezone.utc),
    }
    record.update(_metric_record("train", candidate.get("train_metrics")))
    record.update(_metric_record("validation", candidate.get("validation_metrics")))
    return record


def _test_metrics_for_selected_model(
    context: TrainingContext,
    target: str,
    selected_candidate: dict | None,
    champion_artifact_dir: str | None,
) -> dict | None:
    test_df = get_comparable_split(target, context.datasets[target]["test"])
    if test_df.empty:
        logger.warning("No comparable persistence/test rows are available for %s.", target)
        return None
    actual = get_actual_values(target, test_df)
    if selected_candidate is not None:
        predictions = selected_candidate["predict_split"](test_df)
    elif champion_artifact_dir is not None:
        predictions, _ = predict_registered_artifact(
            champion_artifact_dir,
            context,
            target,
            "test",
            split_df=test_df,
        )
    else:
        return None

    predictions = validate_prediction_array(
        target, predictions, len(test_df), model_label="selected model"
    )
    metrics = evaluate_predictions(target, actual, predictions)
    logger.info(
        "Final held-out test | %s | RMSE/primary score %.5f | MAE %.5f | n=%s",
        target,
        float(metrics["rmse"]),
        float(metrics["mae"]),
        int(metrics["n_samples"]),
    )
    return metrics


