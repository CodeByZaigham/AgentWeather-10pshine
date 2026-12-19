"""Train Random Forest candidates for AgentWeather forecast targets."""

from __future__ import annotations

import logging

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.training.model_common import (
    TrainingContext,
    MIN_COMPARABLE_VALIDATION_ROWS,
    get_comparable_split,
    validate_prediction_array,
    evaluate_predictions,
    feature_matrix,
    get_actual_values,
    get_target_splits,
    primary_validation_score,
    select_usable_features,
)

logger = logging.getLogger(__name__)


RANDOM_FOREST_PARAMETERS = {
    "n_estimators": 250,
    "max_depth": 18,
    "min_samples_leaf": 2,
    "max_features": 1.0,
    "random_state": 42,
    "n_jobs": -1,
}


