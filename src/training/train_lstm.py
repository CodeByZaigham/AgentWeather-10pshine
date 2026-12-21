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


def train_target(context: TrainingContext, target: str) -> dict:
    """Train an LSTM to map 24 hourly feature rows to the t+24 target."""
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    splits = get_target_splits(context, target)
    train_df = splits["train"]
    validation_df = get_comparable_split(target, splits["validation"])
    if len(validation_df) < MIN_COMPARABLE_VALIDATION_ROWS:
        raise ValueError(
            f"Only {len(validation_df)} comparable validation rows are available for "
            f"{target}; at least {MIN_COMPARABLE_VALIDATION_ROWS} are required "
            "to compare fairly with the persistence baseline."
        )

    # Build training sequences first so fully-missing training features can be
    # removed before the imputers/scalers are fitted.
    initial_columns = list(context.feature_columns)
    raw_train, train_rows = _make_sequences(context, train_df, initial_columns)
    finite_features = np.isfinite(raw_train).any(axis=(0, 1))
    feature_columns = [
        column for column, keep in zip(initial_columns, finite_features) if keep
    ]
    if not feature_columns:
        raise ValueError("No LSTM input feature has a finite training observation.")

    if len(feature_columns) != len(initial_columns):
        raw_train, train_rows = _make_sequences(context, train_df, feature_columns)

    raw_validation, validation_rows = _make_sequences(
        context,
        validation_df,
        feature_columns,
    )

    n_train, steps, feature_count = raw_train.shape
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_flat = raw_train.reshape(-1, feature_count)
    train_imputed = imputer.fit_transform(train_flat)
    train_scaled = scaler.fit_transform(train_imputed).reshape(
        n_train, steps, feature_count
    ).astype(np.float32)
    validation_scaled = _transform_sequences(raw_validation, imputer, scaler)

    y_train = get_actual_values(target, train_rows)
    y_validation = get_actual_values(target, validation_rows)
    target_scaler = StandardScaler()
    y_train_scaled = target_scaler.fit_transform(y_train).astype(np.float32)
    y_validation_scaled = target_scaler.transform(y_validation).astype(np.float32)

    output_size = int(y_train.shape[1])
    model = LSTMForecastNet(
        input_size=feature_count,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        output_size=output_size,
        dropout=DROPOUT,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_function = nn.MSELoss()

    train_dataset = TensorDataset(
        torch.from_numpy(train_scaled),
        torch.from_numpy(y_train_scaled),
    )
    loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
    )
    validation_x_tensor = torch.from_numpy(validation_scaled)
    validation_y_tensor = torch.from_numpy(y_validation_scaled)

    best_state = copy.deepcopy(model.state_dict())
    best_validation_loss = float("inf")
    epochs_without_improvement = 0
    completed_epochs = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            predictions = model(batch_x)
            loss = loss_function(predictions, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_loss = float(
                loss_function(model(validation_x_tensor), validation_y_tensor).item()
            )

        completed_epochs = epoch
        if validation_loss < best_validation_loss - 1e-6:
            best_validation_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        logger.info(
            "LSTM | %s | epoch %s/%s | validation_loss=%.6f",
            target,
            epoch,
            EPOCHS,
            validation_loss,
        )
        if epochs_without_improvement >= PATIENCE:
            logger.info("LSTM early stopping triggered for %s.", target)
            break

    model.load_state_dict(best_state)
    train_predictions = _predict_network(model, train_scaled, target_scaler)
    validation_predictions = _predict_network(
        model,
        validation_scaled,
        target_scaler,
    )

    validation_predictions = validate_prediction_array(
        target, validation_predictions, len(validation_df), model_label="LSTM"
    )

    train_metrics = evaluate_predictions(target, y_train, train_predictions)
    validation_metrics = evaluate_predictions(
        target,
        y_validation,
        validation_predictions,
    )
    score = primary_validation_score(target, validation_metrics)

    preprocessing = {
        "imputer": imputer,
        "scaler": scaler,
        "target_scaler": target_scaler,
        "feature_columns": feature_columns,
        "lookback_hours": LOOKBACK_HOURS,
    }
    architecture = {
        "input_size": feature_count,
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "output_size": output_size,
        "dropout": DROPOUT,
    }
    state_dict = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }

    def predict_split(split_df):
        raw, kept = _make_sequences(context, split_df, feature_columns)
        if len(kept) != len(split_df):
            raise ValueError("LSTM prediction split has rows without complete windows.")
        scaled = _transform_sequences(raw, imputer, scaler)
        return _predict_network(model, scaled, target_scaler)

    logger.info(
        "LSTM | %s | validation primary score: %.5f | epochs=%s",
        target,
        score,
        completed_epochs,
    )
    return {
        "target": target,
        "algorithm": "lstm",
        "model_family": "deep_learning",
        "artifact_type": "pytorch_lstm",
        "model": model,
        "state_dict": state_dict,
        "preprocessing": preprocessing,
        "architecture": architecture,
        "feature_columns": feature_columns,
        "train_metrics": train_metrics,
        "validation_metrics": validation_metrics,
        "validation_primary_score": score,
        "validation_predictions": validation_predictions,
        "validation_actual": y_validation,
        "train_n_samples": int(len(train_rows)),
        "validation_n_samples": int(len(validation_rows)),
        "model_parameters": {
            **architecture,
            "lookback_hours": LOOKBACK_HOURS,
            "epochs_requested": EPOCHS,
            "epochs_completed": completed_epochs,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "early_stopping_patience": PATIENCE,
            "best_validation_loss": best_validation_loss,
        },
        "predict_split": predict_split,
    }
