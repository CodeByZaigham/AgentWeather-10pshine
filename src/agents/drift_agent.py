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


def run(state: AgentState, deps: Deps) -> dict:
    if not _due(state, deps):
        logger.info("%s: last check was less than %sh ago; skipping.", AGENT, config.DRIFT_CHECK_EVERY_HOURS)
        return {"drift_events": [], "retrain_requested": False}

    features = state.get("features")
    if features is None:
        features = deps.load_features()

    events = data_drift_events(features)
    ledger = deps.store.read(
        config.FORECAST_LEDGER,
        since=deps.now - pd.Timedelta(hours=config.MODEL_DRIFT_WINDOW_HOURS + 48),
    )
    events += model_drift_events(ledger, features, deps.validation_scores())

    drifted = [e for e in events if e["drifted"]]
    action_for_drifted = "none"
    retrain_requested = False
    updates = {"last_drift_check_at": str(deps.now)}

    if drifted:
        last_trigger = state.get("persisted", {}).get("last_retrain_trigger_at")
        in_cooldown = last_trigger is not None and deps.now - pd.Timestamp(last_trigger) < pd.Timedelta(hours=config.RETRAIN_COOLDOWN_HOURS)
        if in_cooldown:
            action_for_drifted = "cooldown_active_no_new_retrain"
        else:
            lines = [
                f"- {e['metric']} ({e['drift_type']} drift): score {e['score']:.2f} > threshold {e['threshold']}"
                for e in drifted
            ]
            reason = "drift: " + ", ".join(f"{e['metric']}/{e['drift_type']}" for e in drifted)
            notified = deps.notify_team(
                f"AgentWeather drift detected ({len(drifted)} metric check(s))",
                "The Drift Agent crossed its thresholds:\n" + "\n".join(lines) + f"\n\nRun: {deps.run_id}",
            )
            dispatched = deps.dispatch_retraining(reason)
            action_for_drifted = f"{dispatched}; {notified}"
            retrain_requested = dispatched == "retraining_triggered"
            if dispatched in {"retraining_triggered", "retrain_recommended_no_github_credentials"}:
                updates["last_retrain_trigger_at"] = str(deps.now)

    for event in events:
        deps.store.append(
            config.DRIFT_LOG,
            {
                "checked_at": deps.now,
                "metric": event["metric"],
                "drift_type": event["drift_type"],
                "score": event["score"],
                "threshold": event["threshold"],
                "drifted": event["drifted"],
                "action": action_for_drifted if event["drifted"] else "none",
                "details_json": json.dumps(event["details"], default=str),
                "run_id": deps.run_id,
            },
        )

    logger.info("%s: %s check(s), %s drifted, action=%s", AGENT, len(events), len(drifted), action_for_drifted)
    return {"drift_events": events, "retrain_requested": retrain_requested, "updates": updates}
