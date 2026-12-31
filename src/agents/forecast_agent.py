"""Forecast Agent: loads the newest features and each champion model, produces the
24-hour-ahead forecast for every metric, saves it to the Forecast Ledger (Feature
Store) and hands the forecast table to the other agents through the graph state.

Runs hourly, right after ingestion + feature engineering (see hourly-pipeline.yml).
"""

from __future__ import annotations

import logging

from src.agents import config
from src.agents.forecasting import make_forecast
from src.agents.state import AgentState, Deps

logger = logging.getLogger(__name__)
AGENT = "forecast_agent"


def run(state: AgentState, deps: Deps) -> dict:
    features = deps.load_features()
    result = make_forecast(features, deps.engine, issued_at=deps.now, run_id=deps.run_id)

    deps.store.append(config.FORECAST_LEDGER, result.rows)
    for metric, error in result.failures:
        deps.store.log_failure(
            agent=AGENT, kind="node_exception", status="champion_prediction_failed",
            error=f"{metric}: {error}", fallback="persistence_baseline", run_id=deps.run_id,
        )
    for note in result.notes:
        logger.warning("%s: %s", AGENT, note)

    summary = {
        metric: {"source": info["source"], "algorithm": info["algorithm"], "version": info["model_version"]}
        for metric, info in result.models.items()
    }
    return {
        "features": features,
        "forecast": result.wide,
        "forecast_status": "ok",
        "forecast_meta": {
            "notes": result.notes,
            "models": summary,
            "latest_observation": str(result.latest_observation),
            "data_age_hours": result.data_age_hours,
            "rows": len(result.rows),
        },
        "updates": {
            "last_forecast_issued_at": str(deps.now),
            "last_forecast_models": summary,
        },
    }
