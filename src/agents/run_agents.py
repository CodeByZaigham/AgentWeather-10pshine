"""Command-line entry point for one run of the agent graph.

    python -m src.agents.run_agents                 # normal hourly run (Hopsworks)
    python -m src.agents.run_agents --store local   # keep every log in data/logs_local
    python -m src.agents.run_agents --force-report --force-drift
    python -m src.agents.run_agents --no-llm        # exercise the template fallbacks
    python -m src.agents.run_agents --no-models     # persistence baseline only

Exit code is 1 when the Forecast Agent failed (so the GitHub Actions run turns red),
0 otherwise. A failure inside the other agents is logged and does not fail the run.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import uuid

import pandas as pd
from dotenv import load_dotenv

from src.agents import notify
from src.agents.graph import run_graph
from src.agents.llm import LLMClient
from src.agents.state import Deps
from src.agents.store import LedgerStore, utcnow

logger = logging.getLogger("agentweather.agents")


def build_deps(args) -> Deps:
    run_id = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    store = LedgerStore(args.store)
    llm = LLMClient(store, run_id, enabled=not args.no_llm)

    engine = None
    if not args.no_models:
        from src.agents.forecasting import ChampionEngine

        engine = ChampionEngine()

    from src.agents.forecasting import load_feature_history

    return Deps(
        store=store,
        llm=llm,
        run_id=run_id,
        now=utcnow(),
        load_features=load_feature_history,
        engine=engine,
        validation_scores=engine.champion_scores if engine else (lambda: {}),
        notify_team=notify.notify_team,
        dispatch_retraining=notify.dispatch_retraining,
        force_report=args.force_report,
        force_drift=args.force_drift,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the AgentWeather agent graph once.")
    parser.add_argument("--store", choices=["auto", "hopsworks", "local"], default="auto")
    parser.add_argument("--force-report", action="store_true")
    parser.add_argument("--force-drift", action="store_true")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--no-models", action="store_true", help="skip the Model Registry; persistence baseline only")
    args = parser.parse_args(argv)

    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    deps = build_deps(args)
    final = run_graph(deps)

    summary = {
        "run_id": deps.run_id,
        "forecast_status": final.get("forecast_status", "failed"),
        "forecast_models": final.get("forecast_meta", {}).get("models", {}),
        "forecast_notes": final.get("forecast_meta", {}).get("notes", []),
        "active_alerts": [a["rule_id"] + f":L{a['level']}" for a in final.get("alerts", [])],
        "new_alert": final.get("new_alert", False),
        "report": (final.get("report") or {}).get("headline"),
        "drift_checks": len(final.get("drift_events", [])),
        "drifted": [f"{e['metric']}/{e['drift_type']}" for e in final.get("drift_events", []) if e["drifted"]],
        "retrain_requested": final.get("retrain_requested", False),
        "agent_errors": final.get("errors", []),
        "log_writes": deps.store.last_flush,
    }
    print(json.dumps(summary, indent=2, default=str))
    return 0 if summary["forecast_status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
