"""Shared prediction helpers for registered AgentWeather model artifacts."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.training.model_architectures import LSTMForecastNet

logger = logging.getLogger(__name__)


def _naive_utc_timestamp(value) -> pd.Timestamp:
    timestamp = pd.to_datetime(value, utc=True)
    return timestamp.tz_localize(None)


def build_hourly_source_series(
    joined_data: pd.DataFrame,
    source_column: str,
) -> pd.Series:
    """Return a continuous UTC-naive hourly observed target series."""
    if source_column not in joined_data.columns:
        raise ValueError(f"Missing SARIMAX source column: {source_column}")
    frame = joined_data[["timestamp", source_column]].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_localize(None)
    frame[source_column] = pd.to_numeric(frame[source_column], errors="coerce")
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp")
    series = frame.set_index("timestamp")[source_column].astype(float)
    if series.empty:
        raise ValueError(f"No observations found for SARIMAX source '{source_column}'.")
    full_index = pd.date_range(series.index.min(), series.index.max(), freq="h")
    return series.reindex(full_index)


