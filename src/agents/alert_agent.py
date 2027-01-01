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


def _validator(expected_rule_ids: set[str]):
    def check(parsed: dict) -> tuple[bool, str]:
        try:
            items = {item["rule_id"]: item for item in parsed["alerts"]}
        except (KeyError, TypeError):
            return False, "Response is not the expected JSON structure."
        for rule_id in expected_rule_ids:
            item = items.get(rule_id)
            if not item:
                return False, f"Missing hazard {rule_id}."
            for audience in AUDIENCES:
                value = item.get(audience)
                if not isinstance(value, str) or not 10 <= len(value.strip()) <= 700:
                    return False, f"Missing or unusable '{audience}' message for {rule_id}."
        return True, ""

    return check


def write_messages(hazards: list[dict], deps: Deps) -> tuple[dict[str, dict], str]:
    """Return ({rule_id: {audience: text}}, 'llm' | 'template')."""
    result = deps.llm.invoke(
        agent=AGENT,
        purpose="alert_messages",
        prompt=ALERT_PROMPT,
        inputs={"facts": _facts(hazards)},
        parser=JsonOutputParser(),
        validator=_validator({h["rule_id"] for h in hazards}),
        temperature=0.2,
        max_tokens=1500,
        json_mode=True,
    )
    if result.ok:
        items = {item["rule_id"]: item for item in result.value["alerts"]}
        return {h["rule_id"]: {a: items[h["rule_id"]][a].strip() for a in AUDIENCES} for h in hazards}, "llm"

    # Every failed attempt is already in the call and failure logs (see llm.py).
    logger.warning("%s: using template wording (%s).", AGENT, result.status)
    return {h["rule_id"]: template_messages(h) for h in hazards}, "template"


def _to_jsonable(alert: dict) -> dict:
    return {k: (str(v) if isinstance(v, pd.Timestamp) else v) for k, v in alert.items()}


