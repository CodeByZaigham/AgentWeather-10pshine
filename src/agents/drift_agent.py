"""Drift Agent: detects data drift and model drift, alerts the team and requests an
extra training run when a threshold is crossed.

* Runs inside the hourly graph but only does work every DRIFT_CHECK_EVERY_HOURS
  (state key `last_drift_check_at`); `--force-drift` overrides that.
* Every check is written to the drift log (time, metric, drift type, score,
  threshold, action), drifted or not, so the dashboard can chart the scores.
* When anything has drifted, the team is notified and `daily-training.yml` is
  dispatched, unless a retrain was already requested within RETRAIN_COOLDOWN_HOURS.
  The cooldown matters: retraining cannot cure a seasonal swing or a sensor fault,
  and without it a persistent drift would launch a training run every few hours.
"""

from __future__ import annotations

import json
import logging

import pandas as pd

from src.agents import config
from src.agents.drift import data_drift_events, model_drift_events
from src.agents.state import AgentState, Deps

logger = logging.getLogger(__name__)
AGENT = "drift_agent"


def _due(state: AgentState, deps: Deps) -> bool:
    if deps.force_drift:
        return True
    last = state.get("persisted", {}).get("last_drift_check_at")
    return last is None or deps.now - pd.Timestamp(last) >= pd.Timedelta(hours=config.DRIFT_CHECK_EVERY_HOURS)


