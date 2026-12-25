"""Hopsworks Model Registry and champion promotion utilities."""

from __future__ import annotations

import json
import logging
import math
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.training.training_store import get_or_create_delta_feature_group

logger = logging.getLogger(__name__)

CHAMPION_GROUP_NAME = "karachi_model_champions"
CHAMPION_GROUP_VERSION = 1
EVALUATION_GROUP_NAME = "karachi_model_evaluations"
EVALUATION_GROUP_VERSION = 1
MODEL_NAME_PREFIX = "agentweather_"


def model_registry_name(target: str) -> str:
    return f"{MODEL_NAME_PREFIX}{target}_forecaster"


def _finite_metrics(candidate: dict, baseline_score: float) -> dict[str, float]:
    validation = candidate["validation_metrics"]
    values = {
        "validation_primary_score": candidate["validation_primary_score"],
        "baseline_validation_primary_score": baseline_score,
        "validation_rmse": validation.get("rmse"),
        "validation_mae": validation.get("mae"),
        "validation_r2": validation.get("r2"),
        "validation_circular_mae_degrees": validation.get("circular_mae_degrees"),
        "validation_circular_rmse_degrees": validation.get("circular_rmse_degrees"),
        "validation_sin_rmse": validation.get("sin_rmse"),
        "validation_sin_mae": validation.get("sin_mae"),
        "validation_sin_r2": validation.get("sin_r2"),
        "validation_cos_rmse": validation.get("cos_rmse"),
        "validation_cos_mae": validation.get("cos_mae"),
        "validation_cos_r2": validation.get("cos_r2"),
    }
    result: dict[str, float] = {}
    for key, value in values.items():
        if value is None:
            continue
        numeric = float(value)
        if math.isfinite(numeric):
            result[key] = numeric
    return result


def _write_candidate_artifacts(candidate: dict, run_id: str, baseline_score: float, directory: Path) -> dict:
    artifact_type = candidate["artifact_type"]
    metadata = {
        "metadata_version": 1,
        "project": "AgentWeather",
        "city": "Karachi",
        "target": candidate["target"],
        "algorithm": candidate["algorithm"],
        "model_family": candidate["model_family"],
        "artifact_type": artifact_type,
        "forecast_horizon_hours": 24,
        "horizon_hours": 24,
        "training_run_id": run_id,
        "training_provenance": candidate.get("training_provenance", {}),
        "feature_columns": list(candidate.get("feature_columns", [])),
        "model_parameters": candidate.get("model_parameters", {}),
        "validation_primary_score": float(candidate["validation_primary_score"]),
        "baseline_validation_primary_score": float(baseline_score),
        "validation_metrics": candidate["validation_metrics"],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    if artifact_type == "sklearn":
        joblib.dump(candidate["model"], directory / "model.joblib", compress=3)
    elif artifact_type == "sarimax":
        # Store only the fitted parameters (~1 KB). The full statsmodels results
        # object was ~600 MB per target because it carries per-timestep Kalman
        # matrices; inference rebuilds the state from Feature Store data.
        parameters = candidate["model_parameters"]
        bundle = {
            "params": [
                np.asarray(result.params, dtype=float)
                for result in candidate["model_bundle"]["results"]
            ],
            "order": list(parameters["order"]),
            "seasonal_order": list(parameters["seasonal_order"]),
            "source_columns": candidate["model_bundle"]["source_columns"],
            "training_end_timestamp": candidate["model_bundle"]["training_end_timestamp"],
        }
        joblib.dump(bundle, directory / "model.joblib", compress=3)
    elif artifact_type == "pytorch_lstm":
        torch.save(candidate["state_dict"], directory / "model_state.pt")
        joblib.dump(candidate["preprocessing"], directory / "preprocessing.joblib", compress=3)
        metadata["architecture"] = candidate["architecture"]
    else:
        raise ValueError(f"Unsupported artifact type: {artifact_type}")

    with (directory / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, default=str)
    return metadata


def register_candidate_model(
    model_registry,
    candidate: dict,
    *,
    run_id: str,
    baseline_score: float,
) -> tuple[str, int]:
    """Upload a trained candidate to Hopsworks as an immutable model version.

    Temporary local files are only an SDK upload staging area. The durable
    artifact is stored by Hopsworks Model Registry after save() completes.
    """
    name = model_registry_name(candidate["target"])
    metrics = _finite_metrics(candidate, baseline_score)
    description = (
        f"AgentWeather {candidate['target']} 24-hour forecast candidate; "
        f"algorithm={candidate['algorithm']}; training_run={run_id}. "
        "Validation metrics use a chronological split with a 24-hour embargo."
    )

    with tempfile.TemporaryDirectory(prefix="agentweather_model_upload_") as temporary_dir:
        model_dir = Path(temporary_dir)
        _write_candidate_artifacts(candidate, run_id, baseline_score, model_dir)
        model_handle = model_registry.python.create_model(
            name=name,
            metrics=metrics,
            description=description,
        )
        saved_model = model_handle.save(str(model_dir))

    version = getattr(saved_model, "version", None)
    if version is None:
        version = getattr(model_handle, "version", None)
    if version is None:
        versions = model_registry.get_models(name)
        if not versions:
            raise RuntimeError(
                f"Model Registry save returned no version for '{name}'."
            )
        version = max(int(item.version) for item in versions)

    logger.info(
        "Registered %s candidate for %s as Model Registry version %s.",
        candidate["algorithm"],
        candidate["target"],
        version,
    )
    return name, int(version)


def get_or_create_champion_group(fs):
    return get_or_create_delta_feature_group(
        fs,
        name=CHAMPION_GROUP_NAME,
        version=CHAMPION_GROUP_VERSION,
        description=(
            "Active AgentWeather model champion per forecast target, selected "
            "only after beating persistence and the previous champion on the "
            "same current validation dataset."
        ),
        primary_key=["target"],
        event_time="promoted_at",
    )


def read_champion_record(fs, target: str) -> dict | None:
    group = get_or_create_champion_group(fs)
    if group.id is None:
        return None
    try:
        records = group.read()

    except Exception as exc:
        if "no delta logs found" in str(exc).lower():
            logger.info(
                "No existing champion found for %s. "
                "This is the initial training run.",
                target,
            )
            return None

        raise

    if records is None or records.empty or group.id is None:
        return None
    matches = records.loc[records["target"].astype(str) == str(target)]
    if matches.empty:
        return None
    return matches.sort_values("promoted_at").iloc[-1].to_dict()


def load_registered_artifact(model_registry, name: str, version: int) -> tuple[str, dict]:
    model = model_registry.get_model(name=name, version=int(version))
    if model is None:
        raise RuntimeError(f"Registered model '{name}' version {version} was not found.")
    path = model.download()
    directory = Path(path)
    metadata_path = directory / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Model artifact metadata was not found under downloaded path: {directory}"
        )
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    return str(directory), metadata


def promote_model_champion(
    fs,
    *,
    target: str,
    registry_name: str,
    registry_version: int,
    algorithm: str,
    model_family: str,
    run_id: str,
    validation_score: float,
    baseline_score: float,
    validation_metrics: dict,
) -> None:
    """Upsert the active model pointer after selection has passed validation."""
    group = get_or_create_champion_group(fs)
    now = datetime.now(timezone.utc)
    row = {
        "target": str(target),
        "model_registry_name": str(registry_name),
        "model_registry_version": int(registry_version),
        "algorithm": str(algorithm),
        "model_family": str(model_family),
        "training_run_id": str(run_id),
        "validation_primary_score": float(validation_score),
        "baseline_validation_primary_score": float(baseline_score),
        "validation_metrics_json": json.dumps(validation_metrics, default=str),
        "promoted_at": now.replace(tzinfo=None),
        "promotion_rule": "validation_score_beats_persistence_and_previous_champion",
    }
    group.insert(
        pd.DataFrame([row]),
        overwrite=False,
        operation="upsert",
        write_options={"wait_for_job": True},
    )
    logger.info(
        "Promoted %s v%s as the active %s model.",
        registry_name,
        registry_version,
        target,
    )


def persist_model_evaluations(fs, records: list[dict]) -> None:
    if not records:
        return
    group = get_or_create_delta_feature_group(
        fs,
        name=EVALUATION_GROUP_NAME,
        version=EVALUATION_GROUP_VERSION,
        description=(
            "AgentWeather candidate-model train/validation metrics, persistence "
            "comparisons, registry versions, promotion decisions and final test metrics."
        ),
        primary_key=["run_id", "target", "algorithm"],
        event_time="evaluated_at",
    )
    frame = pd.DataFrame(records)
    frame["evaluated_at"] = pd.to_datetime(frame["evaluated_at"], utc=True).dt.tz_localize(None)
    int_columns = ["train_n_samples", "validation_n_samples", "test_n_samples", "model_registry_version", "promoted"]
    for column in int_columns:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0).astype("int64")
    for column in frame.columns:
        if column.endswith(("_rmse", "_mae", "_r2", "_score", "_degrees")):
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    group.insert(
        frame,
        overwrite=False,
        operation="upsert",
        write_options={"wait_for_job": True},
    )
    logger.info("Persisted %s model evaluation records to %s.", len(frame), EVALUATION_GROUP_NAME)