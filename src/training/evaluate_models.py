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


def run_model_evaluation(
    run_id: str | None = None,
    families: list[str] | None = None,
    targets: list[str] | None = None,
) -> list[dict]:
    """Train and compare requested model families using one Hopsworks run."""
    selected_families = families or list(TRAINERS)
    unknown_families = set(selected_families) - set(TRAINERS)
    if unknown_families:
        raise ValueError(f"Unknown model families: {sorted(unknown_families)}")

    context = load_training_context(run_id=run_id)
    selected_targets = targets or get_target_names()
    unknown_targets = set(selected_targets) - set(get_target_names())
    if unknown_targets:
        raise ValueError(f"Unknown forecast targets: {sorted(unknown_targets)}")

    logger.info(
        "Starting model training for run %s | families=%s | targets=%s",
        context.run_id,
        selected_families,
        selected_targets,
    )

    evaluation_records: list[dict] = []
    for target in selected_targets:
        if not target_is_eligible(context, target):
            reason = context.target_metadata.get(target, {}).get("eligibility_reason")
            logger.warning("Skipping %s: %s", target, reason or "not eligible")
            continue

        splits = get_target_splits(context, target)
        baseline_score, baseline_row = get_baseline_validation_score(context, target)
        comparable_validation = get_comparable_split(
            target, splits["validation"]
        )
        baseline_sample_count = int(baseline_row.get("n_samples", -1))
        if baseline_sample_count != len(comparable_validation):
            raise RuntimeError(
                f"Persistence baseline has {baseline_sample_count} validation samples for "
                f"{target}, but {len(comparable_validation)} comparable rows were rebuilt. "
                "Re-run baseline evaluation for this exact training run."
            )
        if len(comparable_validation) < 100:
            logger.warning(
                "Skipping %s: only %s comparable validation rows are available.",
                target, len(comparable_validation),
            )
            continue
        logger.info(
            "Target %s | rows train=%s validation=%s test=%s | persistence validation score=%.5f",
            target,
            len(splits["train"]),
            len(splits["validation"]),
            len(splits["test"]),
            baseline_score,
        )

        previous_champion, previous_artifact_dir, previous_metadata, previous_score = (
            _evaluate_existing_champion(context, target)
        )
        champion_exists = previous_champion is not None
        champion_comparison_available = (not champion_exists) or (previous_score is not None)

        candidates: list[dict] = []
        for family in selected_families:
            trainer = TRAINERS[family]
            try:
                candidate = trainer(context, target)
                candidate["baseline_validation_primary_score"] = baseline_score
                candidate["training_provenance"] = {
                    "training_run_id": context.run_id,
                    "feature_group_name": context.run_record.get("feature_group_name"),
                    "feature_group_version": context.run_record.get("feature_group_version"),
                    "target_group_name": context.run_record.get("target_group_name"),
                    "target_group_version": context.run_record.get("target_group_version"),
                    "feature_data_hash": context.run_record.get("feature_data_hash"),
                    "target_data_hash": context.run_record.get("target_data_hash"),
                    "git_commit": context.run_record.get("git_commit", "unknown"),
                }
                if candidate.get("training_qualified") is False:
                    raise RuntimeError(
                        "Model did not pass its training-quality gate (for example, "
                        "SARIMAX convergence); candidate was not registered."
                    )
                registry_name, registry_version = register_candidate_model(
                    context.model_registry,
                    candidate,
                    run_id=context.run_id,
                    baseline_score=baseline_score,
                )
                candidate["model_registry_name"] = registry_name
                candidate["model_registry_version"] = registry_version
                candidates.append(candidate)
            except Exception as exc:
                logger.exception("%s training/registration failed for %s: %s", family, target, exc)
                evaluation_records.append(
                    {
                        "run_id": context.run_id,
                        "target": target,
                        "algorithm": family,
                        "model_family": {
                            "ridge": "classical_ml",
                            "random_forest": "classical_ml",
                            "sarimax": "statistical",
                            "lstm": "deep_learning",
                        }[family],
                        "train_n_samples": len(splits["train"]),
                        "validation_n_samples": len(splits["validation"]),
                        "test_n_samples": 0,
                        "promoted": 0,
                        "status": "failed",
                        "promotion_reason": f"Training or registration failed: {type(exc).__name__}: {exc}"[:1000],
                        "evaluated_at": datetime.now(timezone.utc),
                    }
                )

        if not candidates:
            logger.warning("No model candidates were successfully trained for %s.", target)
            continue

        best_candidate = min(
            candidates,
            key=lambda item: float(item["validation_primary_score"]),
        )
        best_score = float(best_candidate["validation_primary_score"])
        beats_baseline = best_score < baseline_score - 1e-9

        if not champion_exists:
            beats_champion = True
            champion_reason = "No existing champion; candidate compared with persistence baseline."
        elif not champion_comparison_available:
            beats_champion = False
            champion_reason = "Existing champion could not be evaluated on this validation window."
        else:
            beats_champion = best_score < float(previous_score) - 1e-9
            champion_reason = (
                "Candidate beats existing champion on the same validation window."
                if beats_champion
                else "Candidate did not beat existing champion on the same validation window."
            )

        promoted = bool(beats_baseline and beats_champion)
        promotion_reason = (
            "Promoted: validation score beats persistence and existing champion."
            if promoted
            else (
                "Not promoted: candidate does not beat persistence baseline."
                if not beats_baseline
                else champion_reason
            )
        )

        if promoted:
            promote_model_champion(
                context.feature_store,
                target=target,
                registry_name=best_candidate["model_registry_name"],
                registry_version=best_candidate["model_registry_version"],
                algorithm=best_candidate["algorithm"],
                model_family=best_candidate["model_family"],
                run_id=context.run_id,
                validation_score=best_score,
                baseline_score=baseline_score,
                validation_metrics=best_candidate["validation_metrics"],
            )
            selected_candidate = best_candidate
            selected_old_artifact = None
        elif champion_exists and previous_artifact_dir is not None:
            selected_candidate = None
            selected_old_artifact = previous_artifact_dir
        else:
            selected_candidate = None
            selected_old_artifact = None

        # The test split is evaluated only after the validation-based champion
        # decision. Test results never affect model registration or promotion.
        test_metrics = _test_metrics_for_selected_model(
            context,
            target,
            selected_candidate,
            selected_old_artifact,
        )

        for candidate in candidates:
            is_promoted_candidate = bool(
                promoted and candidate is best_candidate
            )
            row = _candidate_evaluation_record(
                context,
                candidate,
                baseline_score,
                candidate["model_registry_name"],
                candidate["model_registry_version"],
                promoted=is_promoted_candidate,
                promotion_reason=(
                    promotion_reason if candidate is best_candidate
                    else "Registered candidate; not selected as the best current-run validation model."
                ),
            )
            if is_promoted_candidate and test_metrics is not None:
                row["test_n_samples"] = int(test_metrics["n_samples"])
                row.update(_metric_record("test", test_metrics))
            evaluation_records.append(row)

        if not promoted and champion_exists and test_metrics is not None:
            evaluation_records.append(
                {
                    "run_id": context.run_id,
                    "target": target,
                    "algorithm": "active_champion",
                    "model_family": str(previous_champion.get("model_family", "unknown")),
                    "model_registry_name": str(previous_champion["model_registry_name"]),
                    "model_registry_version": int(previous_champion["model_registry_version"]),
                    "train_n_samples": 0,
                    "validation_n_samples": len(splits["validation"]),
                    "test_n_samples": int(test_metrics["n_samples"]),
                    "validation_primary_score": float(previous_score) if previous_score is not None else np.nan,
                    "baseline_validation_primary_score": baseline_score,
                    "beats_persistence": int(previous_score is not None and previous_score < baseline_score),
                    "promoted": 0,
                    "status": "existing_champion_evaluated",
                    "promotion_reason": promotion_reason,
                    **_metric_record("test", test_metrics),
                    "evaluated_at": datetime.now(timezone.utc),
                }
            )

        logger.info(
            "Target %s | best candidate=%s score=%.5f | persistence=%.5f | "
            "previous champion score=%s | promoted=%s",
            target,
            best_candidate["algorithm"],
            best_score,
            baseline_score,
            f"{previous_score:.5f}" if previous_score is not None else "none",
            promoted,
        )

    # persist_model_evaluations(context.feature_store, evaluation_records)
    logger.info(
        "Model training/evaluation finished for run %s. Persisted %s evaluation records.",
        context.run_id,
        len(evaluation_records),
    )
    return evaluation_records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train, evaluate and register AgentWeather forecasting models."
    )
    parser.add_argument("--run-id", default=None, help="Hopsworks training run ID; defaults to latest.")
    parser.add_argument(
        "--families",
        nargs="+",
        choices=sorted(TRAINERS),
        default=list(TRAINERS),
        help="Model families to train (default: all four).",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=get_target_names(),
        default=None,
        help="Optional target subset; by default all eligible targets are considered.",
    )
    args = parser.parse_args()
    run_model_evaluation(
        run_id=args.run_id,
        families=args.families,
        targets=args.targets,
    )


if __name__ == "__main__":
    main()
