"""SHAP and LIME explanations for every forecast target.

What is explained
-----------------
A Random Forest *explainer model* is fitted on each target's training split (the
most recent `MAX_TRAIN_ROWS` rows, a lighter forest than the production one) and
explained with

* SHAP (TreeExplainer)  - GLOBAL importance: mean |SHAP| per feature over a sample
                          of validation rows, plus LOCAL contributions for the newest
                          feature row (the one the current forecast is made from);
* LIME (tabular)        - a second, independent LOCAL explanation of the same row.

Why a surrogate instead of the champion itself: the champion may be an LSTM or
SARIMAX, which TreeExplainer cannot open, and model-agnostic SHAP on an LSTM
over 24-hour windows would be slow and hard to read. The Random Forest is trained
on exactly the same features and labels, so its attributions describe what
drives the target in this data; the dashboard says so. Wind direction is a
two-output model (sin, cos): its global importance averages both outputs and it
has no local/LIME view, because a signed contribution to "sin" is not meaningful
to a reader.

Results are written to the `karachi_explanations` table (the dashboard reads it).

    python -m src.explainability.explain_models                    # every eligible target
    python -m src.explainability.explain_models --targets temperature humidity
    python -m src.explainability.explain_models --store local
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

from src.agents import config
from src.agents.store import LedgerStore, utcnow

logger = logging.getLogger(__name__)

MAX_TRAIN_ROWS = 12_000
N_SHAP_ROWS = 600
N_BACKGROUND_ROWS = 2_000
TOP_GLOBAL = 20
TOP_LOCAL = 10


def _targets_array(target: str, frame: pd.DataFrame) -> np.ndarray:
    if target == "wind_direction":
        return frame[["target_sin", "target_cos"]].to_numpy(dtype=float)
    return pd.to_numeric(frame["target_value"], errors="coerce").to_numpy(dtype=float)


def _numeric(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    values = frame[columns].apply(pd.to_numeric, errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan)


