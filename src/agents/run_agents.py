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


