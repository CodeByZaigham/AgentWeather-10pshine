"""Train PyTorch LSTM candidates on 24-hour historical feature sequences."""

from __future__ import annotations

import copy
import logging

import joblib
import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.training.model_architectures import LSTMForecastNet
from src.training.model_common import (
    TrainingContext,
    MIN_COMPARABLE_VALIDATION_ROWS,
    get_comparable_split,
    validate_prediction_array,
    evaluate_predictions,
    get_actual_values,
    get_target_splits,
    primary_validation_score,
)
from src.training.model_inference import build_sequence_matrix

logger = logging.getLogger(__name__)

LOOKBACK_HOURS = 24
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.15
EPOCHS = 40
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
PATIENCE = 7
RANDOM_SEED = 42


def _make_sequences(context, split_df, feature_columns):
    sequences, kept_rows = build_sequence_matrix(
        context.joined_data,
        split_df,
        feature_columns,
        lookback_hours=LOOKBACK_HOURS,
    )
    if len(kept_rows) != len(split_df):
        dropped = len(split_df) - len(kept_rows)
        logger.warning("Skipped %s rows without a complete %sh feature window.", dropped, LOOKBACK_HOURS)
    if len(kept_rows) == 0:
        raise ValueError("No complete LSTM input sequences could be constructed.")
    return sequences, kept_rows


def _transform_sequences(sequences, imputer, scaler):
    n_samples, steps, feature_count = sequences.shape
    flattened = sequences.reshape(-1, feature_count)
    transformed = scaler.transform(imputer.transform(flattened))
    return transformed.reshape(n_samples, steps, feature_count).astype(np.float32)


def _predict_network(model, sequences, target_scaler, batch_size=512):
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            batch = torch.from_numpy(sequences[start : start + batch_size])
            predictions.append(model(batch).cpu().numpy())
    if not predictions:
        return np.empty((0, target_scaler.mean_.shape[0]), dtype=float)
    scaled = np.concatenate(predictions, axis=0)
    return target_scaler.inverse_transform(scaled).astype(float)


