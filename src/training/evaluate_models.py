"""Train candidates, validate against persistence/current champion, and register.

Run:
    python -m src.training.evaluate_models
    python -m src.training.evaluate_models --run-id <training-run-id>
    python -m src.training.evaluate_models --families ridge random_forest

Model promotion is based only on the validation split. The test split is
queried only after a champion decision and is used for final reporting only.
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone

import numpy as np

from src.training.model_common import (
    TrainingContext,
    evaluate_predictions,
    get_actual_values,
    get_comparable_split,
    validate_prediction_array,
    get_baseline_validation_score,
    get_target_names,
    get_target_splits,
    load_training_context,
    primary_validation_score,
    target_is_eligible,
)
from src.training.model_inference import predict_registered_artifact
from src.training.register_models import (
    load_registered_artifact,
    model_registry_name,
    persist_model_evaluations,
    promote_model_champion,
    read_champion_record,
    register_candidate_model,
)
from src.training.train_lstm import train_target as train_lstm
from src.training.train_random_forest import train_target as train_random_forest
from src.training.train_ridge import train_target as train_ridge
from src.training.train_sarimax import train_target as train_sarimax

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

TRAINERS = {
    "ridge": train_ridge,
    "random_forest": train_random_forest,
    "sarimax": train_sarimax,
    "lstm": train_lstm,
}


