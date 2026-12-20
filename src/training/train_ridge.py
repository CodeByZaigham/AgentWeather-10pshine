"""Train Ridge-regression candidates for AgentWeather forecast targets."""

from __future__ import annotations

import logging

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.training.model_common import (
    TrainingContext,
    MIN_COMPARABLE_VALIDATION_ROWS,
    get_comparable_split,
    validate_prediction_array,
    evaluate_predictions,
    feature_matrix,
    get_target_splits,
    primary_validation_score,
    select_usable_features,
    get_actual_values,
)

logger = logging.getLogger(__name__)


def train_target(context: TrainingContext, target: str) -> dict:
    """Fit one Ridge model and evaluate it on the validation split."""
    splits = get_target_splits(context, target)
    train_df = splits["train"]
    validation_df = get_comparable_split(target, splits["validation"])
    if len(validation_df) < MIN_COMPARABLE_VALIDATION_ROWS:
        raise ValueError(
            f"Only {len(validation_df)} comparable validation rows are available for "
            f"{target}; at least {MIN_COMPARABLE_VALIDATION_ROWS} are required "
            "to compare fairly with the persistence baseline."
        )

    feature_columns = select_usable_features(train_df, context.feature_columns)
    X_train = feature_matrix(train_df, feature_columns)
    X_validation = feature_matrix(validation_df, feature_columns)
    y_train = get_actual_values(target, train_df)
    y_validation = get_actual_values(target, validation_df)

    pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median", add_indicator=True),
            ),
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=10.0)),
        ]
    )
    pipeline.fit(X_train, y_train if target == "wind_direction" else y_train.ravel())

    train_predictions = np.asarray(pipeline.predict(X_train))
    validation_predictions = np.asarray(pipeline.predict(X_validation))
    if train_predictions.ndim == 1:
        train_predictions = train_predictions.reshape(-1, 1)
    if validation_predictions.ndim == 1:
        validation_predictions = validation_predictions.reshape(-1, 1)

    validation_predictions = validate_prediction_array(
        target, validation_predictions, len(validation_df), model_label="Ridge"
    )

    train_metrics = evaluate_predictions(target, y_train, train_predictions)
    validation_metrics = evaluate_predictions(
        target,
        y_validation,
        validation_predictions,
    )
    score = primary_validation_score(target, validation_metrics)

    logger.info(
        "Ridge | %s | validation RMSE/primary score: %.5f",
        target,
        score,
    )
    return {
        "target": target,
        "algorithm": "ridge",
        "model_family": "classical_ml",
        "artifact_type": "sklearn",
        "model": pipeline,
        "feature_columns": feature_columns,
        "train_metrics": train_metrics,
        "validation_metrics": validation_metrics,
        "validation_primary_score": score,
        "validation_predictions": validation_predictions,
        "validation_actual": y_validation,
        "train_n_samples": int(len(train_df)),
        "validation_n_samples": int(len(validation_df)),
        "model_parameters": {"alpha": 10.0},
        "predict_split": lambda split_df: _predict_split(
            pipeline, split_df, feature_columns
        ),
    }


def _predict_split(model, split_df, feature_columns):
    predictions = np.asarray(model.predict(feature_matrix(split_df, feature_columns)))
    if predictions.ndim == 1:
        predictions = predictions.reshape(-1, 1)
    return predictions
