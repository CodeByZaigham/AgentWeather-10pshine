"""The LangGraph graph that wires the four agents together.

    load_state -> forecast_agent -> alert_agent -+-> report_agent -+-> drift_agent -> finalize
                                                 |                 |
                                                 +-(no report due)-+

* `load_state` / `finalize` are plumbing, not agents: they read the shared state
  from the Forecast Ledger at the start of the run and write it back (plus one
  batched flush of every log table) at the end.
* Each agent node is wrapped in `_guard`: an exception inside one agent is
  logged to the failure table and the graph carries on, so a broken report
  never prevents the drift check and a failed forecast still lets drift run.
"""

from __future__ import annotations

import logging
from typing import Callable

import pandas as pd
from langgraph.graph import END, START, StateGraph

from src.agents import alert_agent, drift_agent, forecast_agent, report_agent
from src.agents.state import AgentState, Deps

logger = logging.getLogger(__name__)


def _guard(name: str, function: Callable[[AgentState, Deps], dict], deps: Deps):
    def node(state: AgentState) -> dict:
        try:
            return function(state, deps) or {}
        except Exception as exc:  # noqa: BLE001 - an agent must never take the run down
            logger.exception("%s failed", name)
            message = f"{type(exc).__name__}: {exc}"
            deps.store.log_failure(
                agent=name, kind="node_exception", status=type(exc).__name__,
                error=message, fallback="node_skipped", run_id=deps.run_id,
            )
            result: dict = {"errors": [{"agent": name, "error": message}]}
            if name == forecast_agent.AGENT:
                result["forecast_status"] = "failed"
            return result

    return node


def _load_state(state: AgentState, deps: Deps) -> dict:
    try:
        deps.store.replay_fallback()
    except Exception as exc:
        logger.warning("Could not replay spilled log rows: %s", exc)
    try:
        persisted = deps.store.read_state()
    except Exception as exc:
        logger.warning("Could not read the shared agent state (%s); starting from empty state.", exc)
        deps.store.log_failure(agent="graph", kind="node_exception", status="state_read_failed",
                               error=str(exc), fallback="empty_state", run_id=deps.run_id)
        persisted = {}
    return {"persisted": persisted, "errors": []}


def _alert(state: AgentState, deps: Deps) -> dict:
    if state.get("forecast_status") != "ok":
        return {"alerts": [], "new_alert": False}
    return alert_agent.run(state, deps)


def _report(state: AgentState, deps: Deps) -> dict:
    return report_agent.run(state, deps)


def _finalize(state: AgentState, deps: Deps) -> dict:
    updates = dict(state.get("updates", {}))
    updates["last_run_at"] = str(deps.now)
    updates["last_run_id"] = deps.run_id
    updates["last_run_forecast_status"] = state.get("forecast_status", "failed")
    deps.store.write_state(updates)
    deps.store.flush()
    return {}


def build_graph(deps: Deps):
    def route_after_alert(state: AgentState) -> str:
        return "report_agent" if report_agent.report_trigger(state, deps) else "drift_agent"

    graph = StateGraph(AgentState)
    graph.add_node("load_state", lambda s: _load_state(s, deps))
    graph.add_node("forecast_agent", _guard(forecast_agent.AGENT, forecast_agent.run, deps))
    graph.add_node("alert_agent", _guard(alert_agent.AGENT, _alert, deps))
    graph.add_node("report_agent", _guard(report_agent.AGENT, _report, deps))
    graph.add_node("drift_agent", _guard(drift_agent.AGENT, drift_agent.run, deps))
    graph.add_node("finalize", lambda s: _finalize(s, deps))

    graph.add_edge(START, "load_state")
    graph.add_edge("load_state", "forecast_agent")
    graph.add_edge("forecast_agent", "alert_agent")
    graph.add_conditional_edges("alert_agent", route_after_alert, {"report_agent": "report_agent", "drift_agent": "drift_agent"})
    graph.add_edge("report_agent", "drift_agent")
    graph.add_edge("drift_agent", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()


def run_graph(deps: Deps) -> AgentState:
    return build_graph(deps).invoke({})
