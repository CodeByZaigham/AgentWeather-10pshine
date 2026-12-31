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


def data_drift_events(features: pd.DataFrame) -> list[dict]:
    """One event per metric comparing the last 7 days with the seasonal reference."""
    features = features.sort_values("timestamp")
    latest = pd.to_datetime(features["timestamp"], utc=True).max()
    reference, reference_kind = seasonal_reference(features, latest)
    live = features.loc[
        pd.to_datetime(features["timestamp"], utc=True) >= latest - pd.Timedelta(hours=config.DATA_DRIFT_WINDOW_HOURS)
    ]
    events = []
    for metric, columns in DATA_DRIFT_COLUMNS.items():
        scores, ks_values, details = [], [], {}
        for column in columns:
            ref = pd.to_numeric(reference.get(column), errors="coerce").dropna() if column in reference else pd.Series(dtype=float)
            cur = pd.to_numeric(live.get(column), errors="coerce").dropna() if column in live else pd.Series(dtype=float)
            if len(ref) < config.DATA_DRIFT_MIN_REFERENCE_ROWS or len(cur) < config.MODEL_DRIFT_MIN_SAMPLES:
                continue
            scores.append(population_stability_index(ref, cur))
            ks_values.append(float(stats.ks_2samp(ref, cur).statistic))
            details[column] = {"reference_rows": int(len(ref)), "live_rows": int(len(cur))}
        if not scores:
            continue  # not enough data on one side (for example AQI before it has history)
        score = float(np.nanmax(scores))
        events.append(
            {
                "metric": metric,
                "drift_type": "data",
                "score": score,
                "threshold": config.DATA_DRIFT_PSI_THRESHOLD,
                "drifted": int(score > config.DATA_DRIFT_PSI_THRESHOLD),
                "details": {"psi_by_column": dict(zip(columns, scores)), "ks_statistic": ks_values,
                            "reference": reference_kind, **details},
            }
        )
    return events


def _recent_errors(metric: str, matured: pd.DataFrame, actual_features: pd.DataFrame) -> np.ndarray:
    """Forecast errors for one metric (degrees for wind direction)."""
    observed = actual_features.set_index("timestamp")
    joined = matured.join(observed, on="forecast_timestamp", how="inner")
    if metric == "wind_direction":
        actual = np.asarray(wind_direction_degrees(joined["wind_sine"], joined["wind_cosine"]), dtype=float)
        error = (joined["value"].to_numpy(dtype=float) - actual + 180.0) % 360.0 - 180.0
    else:
        error = joined["value"].to_numpy(dtype=float) - pd.to_numeric(joined[config.METRICS[metric]["source"]], errors="coerce").to_numpy(dtype=float)
    return error[np.isfinite(error)]


def model_drift_events(ledger: pd.DataFrame, features: pd.DataFrame, validation_scores: dict[str, float]) -> list[dict]:
    """Recent forecast error vs the champion's validation error, per metric."""
    if ledger is None or ledger.empty or not validation_scores:
        return []
    frame = features.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_localize(None)
    latest = frame["timestamp"].max()
    start = latest - pd.Timedelta(hours=config.MODEL_DRIFT_WINDOW_HOURS)

    forecasts = ledger.loc[
        (ledger["source"] == "champion")
        & (ledger["forecast_timestamp"] <= latest)
        & (ledger["forecast_timestamp"] > start)
    ]
    # the same target hour is re-forecast every hour; judge the most recent forecast of it
    forecasts = forecasts.sort_values("issued_at").drop_duplicates(["metric", "forecast_timestamp"], keep="last")

    events = []
    for metric, validation_error in validation_scores.items():
        rows = forecasts.loc[forecasts["metric"] == metric]
        if rows.empty or not np.isfinite(validation_error) or validation_error <= 0:
            continue
        errors = _recent_errors(metric, rows[["forecast_timestamp", "value"]], frame)
        if len(errors) < config.MODEL_DRIFT_MIN_SAMPLES:
            continue
        recent_rmse = float(np.sqrt(np.mean(errors**2)))
        ratio = recent_rmse / float(validation_error)
        events.append(
            {
                "metric": metric,
                "drift_type": "model",
                "score": ratio,
                "threshold": config.MODEL_DRIFT_RATIO_THRESHOLD,
                "drifted": int(ratio > config.MODEL_DRIFT_RATIO_THRESHOLD),
                "details": {"recent_rmse": recent_rmse, "validation_rmse": float(validation_error), "n_forecasts": int(len(errors))},
            }
        )
    return events
