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


