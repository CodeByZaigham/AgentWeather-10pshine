"""Shared evaluation metrics for AgentWeather regression forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _finite_pairs(
    y_true,
    y_pred,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert two equal-length inputs to finite float arrays."""
    true_values = pd.to_numeric(
        pd.Series(y_true),
        errors="coerce",
    ).to_numpy(dtype=float, na_value=np.nan).reshape(-1)
    predicted_values = pd.to_numeric(
        pd.Series(y_pred),
        errors="coerce",
    ).to_numpy(dtype=float, na_value=np.nan).reshape(-1)

    if true_values.shape[0] != predicted_values.shape[0]:
        raise ValueError(
            "Actual and predicted values must have the same number of rows."
        )

    finite_mask = np.isfinite(true_values) & np.isfinite(predicted_values)
    return true_values[finite_mask], predicted_values[finite_mask]


def regression_metrics(y_true, y_pred) -> dict:
    """Calculate RMSE, MAE and R² on the same finite observation pairs.

    R² is returned as None when it is undefined (fewer than two samples or
    a constant actual target). The number of evaluated pairs is always given.
    """
    actual, predicted = _finite_pairs(y_true, y_pred)
    sample_count = int(actual.size)

    if sample_count == 0:
        return {
            "n_samples": 0,
            "rmse": None,
            "mae": None,
            "r2": None,
        }

    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    mae = float(mean_absolute_error(actual, predicted))

    if sample_count < 2 or np.unique(actual).size < 2:
        r2 = None
    else:
        r2_value = float(r2_score(actual, predicted))
        r2 = r2_value if np.isfinite(r2_value) else None

    return {
        "n_samples": sample_count,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
    }


def _angles_from_components(
    sine_values: np.ndarray,
    cosine_values: np.ndarray,
) -> np.ndarray:
    """Convert sine/cosine direction components to degrees in [0, 360)."""
    return np.mod(np.degrees(np.arctan2(sine_values, cosine_values)), 360.0)


def circular_direction_metrics(
    true_sin,
    true_cos,
    predicted_sin,
    predicted_cos,
) -> dict:
    """Evaluate paired wind-direction components and circular angular error.

    Component RMSE/MAE/R² are included for the two regression outputs. The
    primary direction metrics are circular MAE and RMSE in degrees, where
    angular differences wrap correctly across 0°/360°.
    """
    def as_float_array(values) -> np.ndarray:
        return pd.to_numeric(
            pd.Series(values),
            errors="coerce",
        ).to_numpy(dtype=float, na_value=np.nan).reshape(-1)

    actual_sin = as_float_array(true_sin)
    actual_cos = as_float_array(true_cos)
    predicted_sin = as_float_array(predicted_sin)
    predicted_cos = as_float_array(predicted_cos)

    lengths = {
        actual_sin.size,
        actual_cos.size,
        predicted_sin.size,
        predicted_cos.size,
    }
    if len(lengths) != 1:
        raise ValueError(
            "All four wind-direction component arrays must have equal length."
        )

    finite_mask = (
        np.isfinite(actual_sin)
        & np.isfinite(actual_cos)
        & np.isfinite(predicted_sin)
        & np.isfinite(predicted_cos)
    )

    actual_sin = actual_sin[finite_mask]
    actual_cos = actual_cos[finite_mask]
    predicted_sin = predicted_sin[finite_mask]
    predicted_cos = predicted_cos[finite_mask]

    actual_norm = np.hypot(actual_sin, actual_cos)
    predicted_norm = np.hypot(predicted_sin, predicted_cos)

    # A zero-length vector has no interpretable direction.
    valid_direction = (actual_norm > 1e-8) & (predicted_norm > 1e-8)

    actual_sin = actual_sin[valid_direction]
    actual_cos = actual_cos[valid_direction]
    predicted_sin = predicted_sin[valid_direction]
    predicted_cos = predicted_cos[valid_direction]

    sine_metrics = regression_metrics(actual_sin, predicted_sin)
    cosine_metrics = regression_metrics(actual_cos, predicted_cos)

    if actual_sin.size == 0:
        circular_mae = None
        circular_rmse = None
    else:
        actual_angles = _angles_from_components(actual_sin, actual_cos)
        predicted_angles = _angles_from_components(
            predicted_sin,
            predicted_cos,
        )

        # Shortest signed angular difference in [-180°, 180°).
        angular_errors = (
            (predicted_angles - actual_angles + 180.0) % 360.0
        ) - 180.0
        absolute_errors = np.abs(angular_errors)

        circular_mae = float(np.mean(absolute_errors))
        circular_rmse = float(np.sqrt(np.mean(np.square(angular_errors))))

    return {
        "n_samples": int(actual_sin.size),
        "sin_rmse": sine_metrics["rmse"],
        "sin_mae": sine_metrics["mae"],
        "sin_r2": sine_metrics["r2"],
        "cos_rmse": cosine_metrics["rmse"],
        "cos_mae": cosine_metrics["mae"],
        "cos_r2": cosine_metrics["r2"],
        "circular_mae_degrees": circular_mae,
        "circular_rmse_degrees": circular_rmse,
    }
