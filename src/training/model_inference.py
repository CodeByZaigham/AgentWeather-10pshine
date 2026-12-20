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


def fit_sarimax_component(
    joined_data: pd.DataFrame,
    source_column: str,
    training_end_timestamp,
    *,
    order: tuple[int, int, int] = (1, 0, 1),
    seasonal_order: tuple[int, int, int, int] = (1, 0, 0, 24),
    maxiter: int = 50,
):
    """Fit a SARIMAX component only on observations available by train cutoff."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    series = build_hourly_source_series(joined_data, source_column)
    training_end = _naive_utc_timestamp(training_end_timestamp)
    endog = series.loc[:training_end]
    first_valid = endog.first_valid_index()
    if first_valid is None:
        raise ValueError(
            f"SARIMAX source '{source_column}' has no finite training observations."
        )
    endog = endog.loc[first_valid:]
    finite_count = int(endog.notna().sum())
    if finite_count < 100:
        raise ValueError(
            f"SARIMAX source '{source_column}' has only {finite_count} finite training "
            "observations; at least 100 are required."
        )

    model = SARIMAX(
        endog=endog,
        order=order,
        seasonal_order=seasonal_order,
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
        simple_differencing=False,
    )
    result = model.fit(disp=False, maxiter=maxiter)
    converged = bool(getattr(result, "mle_retvals", {}).get("converged", True))
    if not converged:
        logger.warning(
            "SARIMAX did not report convergence for source '%s'.",
            source_column,
        )
    return result, series, endog.index.max(), converged


def rolling_sarimax_predictions(
    results: list,
    source_columns: list[str],
    series_list: list[pd.Series],
    training_end_timestamp,
    split_df: pd.DataFrame,
    horizon_hours: int = 24,
) -> np.ndarray:
    """Simulate 24-hour rolling-origin forecasts using only then-known values.

    For each forecast origin, observed target values are appended only through
    that origin. The final point of the 24-step SARIMAX forecast is evaluated
    against the label at origin + 24 hours.
    """
    if not results or len(results) != len(source_columns) or len(results) != len(series_list):
        raise ValueError("SARIMAX result, source-column and series counts must match.")

    ordered = split_df.sort_values("timestamp").reset_index(drop=True)
    if ordered.empty:
        return np.empty((0, len(results)), dtype=float)

    current_results = list(results)
    current_last_times = [_naive_utc_timestamp(training_end_timestamp) for _ in results]
    predictions: list[list[float]] = []

    for row in ordered.itertuples(index=False):
        origin = _naive_utc_timestamp(getattr(row, "timestamp"))
        row_predictions: list[float] = []

        for idx, (result, series) in enumerate(zip(current_results, series_list)):
            last_time = current_last_times[idx]
            if origin < last_time:
                raise ValueError(
                    "SARIMAX validation/test origins must follow the training cutoff."
                )
            if origin > last_time:
                update_index = pd.date_range(
                    start=last_time + pd.Timedelta(hours=1),
                    end=origin,
                    freq="h",
                )
                update_values = series.reindex(update_index)
                update_values.index = update_index
                result = result.append(update_values, refit=False)
                current_results[idx] = result
                current_last_times[idx] = origin

            forecast = result.get_forecast(steps=horizon_hours).predicted_mean
            value = float(pd.to_numeric(pd.Series([forecast.iloc[-1]]), errors="coerce").iloc[0])
            row_predictions.append(value)

        predictions.append(row_predictions)

    return np.asarray(predictions, dtype=float)


def build_sequence_matrix(
    joined_data: pd.DataFrame,
    rows: pd.DataFrame,
    feature_columns: list[str],
    lookback_hours: int = 24,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Build contiguous historical feature windows ending at each row timestamp."""
    if lookback_hours < 1:
        raise ValueError("lookback_hours must be positive.")
    frame = joined_data[["timestamp", *feature_columns]].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    frame = frame.drop_duplicates("timestamp", keep="last")

    for column in feature_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame[feature_columns] = frame[feature_columns].replace([np.inf, -np.inf], np.nan)

    index = pd.DatetimeIndex(frame["timestamp"])
    matrix = frame[feature_columns].to_numpy(dtype=np.float32)
    positions = index.get_indexer(pd.to_datetime(rows["timestamp"], utc=True))

    sequences: list[np.ndarray] = []
    kept_positions: list[int] = []
    for row_position, end_position in enumerate(positions):
        if end_position < lookback_hours - 1:
            continue
        start_position = end_position - lookback_hours + 1
        window_index = index[start_position : end_position + 1]
        expected_index = pd.date_range(
            end= index[end_position],
            periods=lookback_hours,
            freq="h",
        )
        if not window_index.equals(expected_index):
            continue
        sequences.append(matrix[start_position : end_position + 1])
        kept_positions.append(row_position)

    if not sequences:
        empty = np.empty((0, lookback_hours, len(feature_columns)), dtype=np.float32)
        return empty, rows.iloc[0:0].copy()

    return np.stack(sequences).astype(np.float32), rows.iloc[kept_positions].reset_index(drop=True)


