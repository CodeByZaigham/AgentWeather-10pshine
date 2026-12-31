"""Shared state and dependencies for the LangGraph agent graph.

`AgentState` is what flows between the nodes *within* one run.
`state["persisted"]` is what survives *between* runs: it is loaded from the
Forecast Ledger (`karachi_agent_state` table) at the start of each run and
saved back at the end, so the agents remember things like the last alert
signature, when the last report was written and when retraining was last
requested.

`Deps` carries everything with side effects (store, LLM, Hopsworks, GitHub).
Passing them in, instead of importing them inside the agents, is what lets the
tests run the whole graph offline with fakes.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Annotated, Any, Callable, TypedDict

import pandas as pd

from src.agents.llm import LLMClient
from src.agents.store import LedgerStore


def _merge(left: dict | None, right: dict | None) -> dict:
    """Reducer: each node adds its own keys to `updates` instead of replacing the dict."""
    return {**(left or {}), **(right or {})}


class AgentState(TypedDict, total=False):
    persisted: dict                       # loaded from / saved to the Forecast Ledger
    features: Any                         # DataFrame, shared by the agents within a run
    forecast: Any                         # wide DataFrame (index = forecast time, one column per metric)
    forecast_status: str                  # ok | failed
    forecast_meta: dict
    alerts: list[dict]
    new_alert: bool
    alert_signature: list[str]
    report: dict | None
    report_trigger: str | None
    drift_events: list[dict]
    retrain_requested: bool
    updates: Annotated[dict, _merge]      # persisted keys to write at the end of the run
    errors: Annotated[list[dict], operator.add]


@dataclass
class Deps:
    store: LedgerStore
    llm: LLMClient
    run_id: str
    now: pd.Timestamp                                     # naive UTC
    load_features: Callable[[], pd.DataFrame]
    engine: Any = None                                    # ChampionEngine (None -> persistence only)
    validation_scores: Callable[[], dict] = field(default=lambda: {})
    notify_team: Callable[[str, str], str] = field(default=lambda title, body: "not_configured")
    dispatch_retraining: Callable[[str], str] = field(default=lambda reason: "not_configured")
    force_report: bool = False
    force_drift: bool = False
