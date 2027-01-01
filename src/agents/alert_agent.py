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

SYSTEM_PROMPT = (
    "You write short public-safety weather alerts for Karachi, Pakistan. "
    "Use ONLY the facts given; never invent numbers, places or times. "
    "For every hazard write three messages of at most 40 words each, in plain language, "
    "starting with the risk and ending with one clear action: "
    "'public' for the general public, 'sensitive_groups' for children, the elderly, pregnant people "
    "and people with heart, lung or kidney conditions, and 'outdoor_workers' for people working outside. "
    "Do not quote clock times or exact numbers: these messages stay in use for several hours while the "
    "forecast is updated, so describe timing loosely (this afternoon, tonight, tomorrow morning). "
    'Reply with JSON only, in this shape: {{"alerts": [{{"rule_id": "...", "public": "...", '
    '"sensitive_groups": "...", "outdoor_workers": "..."}}]}}'   # doubled braces: literal braces in a template
)

ALERT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Hazards in the 24-hour forecast:\n{facts}"),
    ]
)


def _facts(hazards: list[dict]) -> str:
    return json.dumps(
        [
            {
                "rule_id": h["rule_id"],
                "hazard": h["title"],
                "severity": h["level_name"],
                "forecast_peak": round(h["peak_value"], 1),
                "unit": h["unit"],
                "peak_time_karachi": local_label(h["peak_time"]),
                "from_karachi": local_label(h["window_start"]),
                "until_karachi": local_label(h["window_end"]),
            }
            for h in hazards
        ],
        indent=1,
    )


