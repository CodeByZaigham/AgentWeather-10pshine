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


def _sarimax_model(endog, order, seasonal_order):
    """Single place that defines the SARIMAX specification (fit and rebuild)."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    return SARIMAX(
        endog=endog,
        order=tuple(order),
        seasonal_order=tuple(seasonal_order),
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
        simple_differencing=False,
    )


def rebuild_sarimax_result(
    joined_data: pd.DataFrame,
    source_column: str,
    training_end_timestamp,
    params,
    order,
    seasonal_order,
):
    """Recreate a fitted SARIMAX result from stored parameters only.

    The registry artifact keeps just the fitted parameters (about 1 KB) instead
    of the full statsmodels results object (hundreds of MB). The Kalman filter
    state is recomputed from the Feature Store series with those parameters.
    """
    series = build_hourly_source_series(joined_data, source_column)
    training_end = _naive_utc_timestamp(training_end_timestamp)
    endog = series.loc[:training_end]
    endog = endog.loc[endog.first_valid_index():]
    return _sarimax_model(endog, order, seasonal_order).smooth(np.asarray(params, dtype=float))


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

    model = _sarimax_model(endog, order, seasonal_order)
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
                result = result.extend(update_values)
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
        # `index` is sorted and de-duplicated, so the window is a contiguous
        # hourly sequence exactly when it spans (lookback_hours - 1) hours.
        # Compare the span rather than using DatetimeIndex.equals(), which
        # returns False when the two indexes have different datetime units
        # (Hopsworks returns microseconds; pd.date_range may build nanoseconds).
        if (index[end_position] - index[start_position]) != pd.Timedelta(
            hours=lookback_hours - 1
        ):
            continue
        sequences.append(matrix[start_position : end_position + 1])
        kept_positions.append(row_position)

    if not sequences:
        empty = np.empty((0, lookback_hours, len(feature_columns)), dtype=np.float32)
        return empty, rows.iloc[0:0].copy()

    return np.stack(sequences).astype(np.float32), rows.iloc[kept_positions].reset_index(drop=True)


def _predict_lstm_artifact(
    artifact_dir: Path,
    metadata: dict,
    context,
    target: str,
    split_df: pd.DataFrame,
) -> np.ndarray:
    preprocess = joblib.load(artifact_dir / "preprocessing.joblib")
    feature_columns = list(preprocess["feature_columns"])
    lookback = int(preprocess["lookback_hours"])
    sequences, kept_rows = build_sequence_matrix(
        context.joined_data,
        split_df,
        feature_columns,
        lookback_hours=lookback,
    )
    if len(kept_rows) != len(split_df):
        raise ValueError(
            f"LSTM could build sequences for {len(kept_rows)} of {len(split_df)} rows."
        )

    n_samples, steps, feature_count = sequences.shape
    flattened = sequences.reshape(-1, feature_count)
    transformed = preprocess["scaler"].transform(
        preprocess["imputer"].transform(flattened)
    )
    transformed = transformed.reshape(n_samples, steps, feature_count).astype(np.float32)

    architecture = metadata["architecture"]
    model = LSTMForecastNet(
        input_size=int(architecture["input_size"]),
        hidden_size=int(architecture["hidden_size"]),
        num_layers=int(architecture["num_layers"]),
        output_size=int(architecture["output_size"]),
        dropout=float(architecture["dropout"]),
    )
    state = torch.load(
        artifact_dir / "model_state.pt",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        tensor = torch.from_numpy(transformed)
        output = model(tensor).cpu().numpy()
    output = preprocess["target_scaler"].inverse_transform(output)
    return output.astype(float)


def predict_registered_artifact(
    artifact_dir: str | Path,
    context,
    target: str,
    split_name: str,
    split_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, dict]:
    """Predict on a named split or an explicitly supplied filtered split.

    `split_df` is used when evaluating on the exact common sample set shared
    with the persistence baseline.
    """
    directory = Path(artifact_dir)
    with (directory / "metadata.json").open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    if split_df is None:
        split_df = context.datasets[target][split_name]
    artifact_type = metadata["artifact_type"]

    if artifact_type == "sklearn":
        model = joblib.load(directory / "model.joblib")
        columns = metadata["feature_columns"]
        from src.training.model_common import feature_matrix

        predictions = np.asarray(model.predict(feature_matrix(split_df, columns)))
        if predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)
        return predictions.astype(float), metadata

    if artifact_type == "sarimax":
        bundle = joblib.load(directory / "model.joblib")
        source_columns = bundle["source_columns"]
        series_list = [
            build_hourly_source_series(context.joined_data, column)
            for column in source_columns
        ]
        if "results" in bundle:  # artifacts registered before the slim format
            fitted_results = bundle["results"]
        else:
            fitted_results = [
                rebuild_sarimax_result(
                    context.joined_data,
                    column,
                    bundle["training_end_timestamp"],
                    params,
                    bundle["order"],
                    bundle["seasonal_order"],
                )
                for column, params in zip(source_columns, bundle["params"])
            ]
        predictions = rolling_sarimax_predictions(
            results=fitted_results,
            source_columns=source_columns,
            series_list=series_list,
            training_end_timestamp=bundle["training_end_timestamp"],
            split_df=split_df,
            horizon_hours=int(metadata["horizon_hours"]),
        )
        return predictions.astype(float), metadata

    if artifact_type == "pytorch_lstm":
        predictions = _predict_lstm_artifact(
            directory,
            metadata,
            context,
            target,
            split_df,
        )
        return predictions.astype(float), metadata

    raise ValueError(f"Unsupported registered model artifact type: {artifact_type}")