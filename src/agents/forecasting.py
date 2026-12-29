"""Inference helpers used by the Forecast Agent.

How a 24-hour forecast is produced
----------------------------------
Your models are *direct* 24-hour-ahead models: the feature row at time `t`
predicts the target at `t + 24h`. The newest 24 feature rows therefore have no
label yet, and predicting them gives one value for each of the next 24 hours
(origin `latest-23` -> `latest+1`, ..., origin `latest` -> `latest+24`).
This is exactly the "forecast-only rows" convention in `prepare_training_data`.

For each target the champion recorded in `karachi_model_champions` is loaded from
the Model Registry and run through the existing `predict_registered_artifact`.
If a target has no champion yet (AQI today, because it fails the sample-count
gate) or its prediction fails, the forecast falls back to the naive baseline
(persistence: the value observed 24 hours earlier). Those rows are labelled
`source = persistence_fallback`, so they are never mistaken for model output.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.agents import config
from src.preprocessing.target_engineering import wind_direction_degrees

logger = logging.getLogger(__name__)


@dataclass
class ForecastResult:
    rows: list[dict] = field(default_factory=list)
    wide: pd.DataFrame = field(default_factory=pd.DataFrame)
    notes: list[str] = field(default_factory=list)
    failures: list[tuple[str, str]] = field(default_factory=list)
    models: dict[str, dict] = field(default_factory=dict)
    latest_observation: pd.Timestamp | None = None
    data_age_hours: float | None = None


# --------------------------------------------------------------------- loading
def load_feature_history() -> pd.DataFrame:
    """Read the complete processed feature history from Hopsworks and validate it."""
    from src.training.data_validation import validate_processed_features
    from src.training.training_store import (
        FEATURE_GROUP_NAME,
        FEATURE_GROUP_VERSION,
        get_feature_store,
    )

    fs = get_feature_store()
    group = fs.get_feature_group(name=FEATURE_GROUP_NAME, version=FEATURE_GROUP_VERSION)
    frame = group.read()
    return validate_processed_features(frame, expected_city=config.CITY)


class ChampionEngine:
    """Looks up each target's champion in Hopsworks and downloads its artifact."""

    def __init__(self):
        from src.feature_store.hopsworks_client import get_hopsworks_project

        project = get_hopsworks_project()
        self.fs = project.get_feature_store()
        self.model_registry = project.get_model_registry()
        self._cache: dict[str, tuple | None] = {}

    def champion(self, target: str):
        """Return (artifact_dir, metadata, champion_record) or None when no champion exists."""
        if target in self._cache:
            return self._cache[target]
        from src.training.register_models import load_registered_artifact, read_champion_record

        record = read_champion_record(self.fs, target)
        loaded = None
        if record is not None:
            directory, metadata = load_registered_artifact(
                self.model_registry,
                str(record["model_registry_name"]),
                int(record["model_registry_version"]),
            )
            loaded = (directory, metadata, record)
        self._cache[target] = loaded
        return loaded

    def champion_scores(self) -> dict[str, float]:
        """Validation primary score of each champion (the 'usual validation error')."""
        from src.training.register_models import read_champion_record

        scores = {}
        for target in config.METRICS:
            try:
                row = read_champion_record(self.fs, target)
                if row is not None:
                    scores[target] = float(row["validation_primary_score"])
            except Exception as exc:  # a missing/unreadable champion table is not fatal
                logger.info("No champion score for %s: %s", target, exc)
        return scores


# ------------------------------------------------------------------ prediction
def _clip(metric: str, values: np.ndarray) -> np.ndarray:
    spec = config.METRICS[metric]
    return np.clip(values, spec["lo"], spec["hi"]) if (spec["lo"] is not None or spec["hi"] is not None) else values


def _persistence(metric: str, features: pd.DataFrame, origins: pd.DataFrame) -> np.ndarray:
    if metric == "wind_direction":
        return np.asarray(wind_direction_degrees(origins["wind_sine"], origins["wind_cosine"]), dtype=float)
    source = config.METRICS[metric]["source"]
    # AQI is observed sparsely; carry the last reading forward for at most 72 hours.
    filled = pd.to_numeric(features[source], errors="coerce").ffill(limit=72)
    return filled.reindex(origins.index).to_numpy(dtype=float)


def _model_predict(engine, metric: str, features: pd.DataFrame, origins: pd.DataFrame):
    from src.training.model_common import validate_prediction_array
    from src.training.model_inference import predict_registered_artifact

    champion = engine.champion(metric)
    if champion is None:
        return None
    directory, metadata, record = champion
    context = SimpleNamespace(joined_data=features, datasets={})
    predictions, _ = predict_registered_artifact(directory, context, metric, "forecast", split_df=origins)
    predictions = validate_prediction_array(metric, predictions, len(origins), model_label=metadata.get("algorithm", "champion"))
    if metric == "wind_direction":
        values = np.asarray(wind_direction_degrees(predictions[:, 0], predictions[:, 1]), dtype=float)
    else:
        values = _clip(metric, predictions[:, 0])
    return values, {
        "algorithm": str(record.get("algorithm", metadata.get("algorithm", ""))),
        "model_name": str(record["model_registry_name"]),
        "model_version": int(record["model_registry_version"]),
    }


