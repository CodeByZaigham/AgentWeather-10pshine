"""Alert Agent: checks the six metrics against FIXED hazard rules and writes alerts
for the general public, sensitive groups and outdoor workers.

* Detection is rule-based (`alert_rules.py`): no LLM decides whether a hazard exists.
* Wording: one LLM call per change in the set of active hazards, returning the three
  audience messages for every hazard as JSON. If the call fails, the JSON is invalid
  or any hazard or audience is missing, the deterministic templates are used instead.
* Hazards that persist unchanged from the previous run reuse their stored wording,
  so a long heatwave costs one LLM call, not one per hour.
* An alert is "new" when its (rule, severity) pair was not active on the previous run.
  A new alert is what triggers an extra Weather Report.
"""

from __future__ import annotations

import json
import logging

import pandas as pd
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.agents import config
from src.agents.alert_rules import (
    alert_signature,
    evaluate_hazards,
    hazard_summary,
    local_label,
    template_messages,
)
from src.agents.state import AgentState, Deps
from src.agents.store import new_id

logger = logging.getLogger(__name__)
AGENT = "alert_agent"
AUDIENCES = ("public", "sensitive_groups", "outdoor_workers")

