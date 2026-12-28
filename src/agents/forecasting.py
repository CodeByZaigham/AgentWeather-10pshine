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


