"""Drift statistics used by the Drift Agent (pure functions, no I/O).

DATA drift   - are the live inputs (last 7 days) distributed like the training
               features? Measured with the Population Stability Index (PSI);
               the Kolmogorov-Smirnov statistic is stored alongside for context.
               PSI < 0.10 no shift, 0.10-0.25 moderate, > 0.25 significant.

               The reference is *seasonally matched*: only training-period rows
               within +/- 21 days of today's day-of-year are used. Without this,
               every December would "drift" from a history that is mostly
               summer, and the agent would retrain forever on a false alarm.

MODEL drift  - is the champion currently making larger errors than it did on
               validation? Measured as  recent RMSE / validation RMSE  over the
               last 7 days of matured forecasts in the Forecast Ledger
               (wind direction uses circular RMSE in degrees, matching how the
               champion was scored). Ratio > 1.5 is drift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.agents import config
from src.preprocessing.target_engineering import wind_direction_degrees

EPSILON = 1e-4

# metric -> feature columns whose live distribution is compared with training
DATA_DRIFT_COLUMNS = {
    "aqi": ["aqi_mean"],
    "temperature": ["temperature"],
    "precipitation": ["precipitation"],
    "rain_probability": ["precipitation_probability"],
    "humidity": ["humidity"],
    "uv_index": ["uv_index"],
    "wind_speed": ["wind_speed"],
    "wind_direction": ["wind_sine", "wind_cosine"],
}


def population_stability_index(reference, live, bins: int = 10) -> float:
    reference = np.asarray(reference, dtype=float)
    live = np.asarray(live, dtype=float)
    reference, live = reference[np.isfinite(reference)], live[np.isfinite(live)]
    if len(reference) == 0 or len(live) == 0:
        return float("nan")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0 if np.allclose(live, reference[0]) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    expected = np.histogram(reference, bins=edges)[0] / len(reference)
    actual = np.histogram(live, bins=edges)[0] / len(live)
    expected, actual = np.clip(expected, EPSILON, None), np.clip(actual, EPSILON, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def seasonal_reference(features: pd.DataFrame, now: pd.Timestamp) -> tuple[pd.DataFrame, str]:
    """Training-period rows from the same time of year as `now`."""
    stamps = pd.to_datetime(features["timestamp"], utc=True)
    now = pd.Timestamp(now).tz_localize("UTC") if pd.Timestamp(now).tzinfo is None else pd.Timestamp(now)
    history = features.loc[stamps < now - pd.Timedelta(days=config.DATA_DRIFT_REFERENCE_GAP_DAYS)]
    if history.empty:
        return history, "none"
    day = pd.to_datetime(history["timestamp"], utc=True).dt.dayofyear.to_numpy()
    distance = np.abs(day - now.dayofyear)
    distance = np.minimum(distance, 365 - distance)
    seasonal = history.loc[distance <= config.DATA_DRIFT_SEASON_WINDOW_DAYS]
    if len(seasonal) >= config.DATA_DRIFT_MIN_REFERENCE_ROWS:
        return seasonal, "seasonal"
    return history, "all_history"


