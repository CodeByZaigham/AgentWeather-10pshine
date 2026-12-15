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


