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


def run(state: AgentState, deps: Deps) -> dict:
    persisted = state.get("persisted", {})
    previous_signature = persisted.get("last_alert_signature", [])
    previous_alerts = {a["rule_id"]: a for a in persisted.get("last_alerts", [])}

    hazards = evaluate_hazards(state["forecast"])
    signature = alert_signature(hazards)
    new_alerts = sorted(set(signature) - set(previous_signature))
    changed = signature != previous_signature

    messages: dict[str, dict] = {}
    source = "template"
    sources: dict[str, str] = {}
    if hazards and changed:
        messages, source = write_messages(hazards, deps)
        sources = {h["rule_id"]: source for h in hazards}
    elif hazards:  # unchanged: keep the wording written when the alert first appeared
        for hazard in hazards:
            old = previous_alerts.get(hazard["rule_id"])
            if old and old.get("messages") and old.get("text_source") == "llm":
                messages[hazard["rule_id"]] = old["messages"]
                sources[hazard["rule_id"]] = "llm"
            else:  # template wording is free to rebuild, and keeps the quoted peak time current
                messages[hazard["rule_id"]] = template_messages(hazard)
                sources[hazard["rule_id"]] = "template"

    alerts = []
    for hazard in hazards:
        alert = {**hazard, "messages": messages[hazard["rule_id"]], "text_source": sources[hazard["rule_id"]], "summary": hazard_summary(hazard)}
        alerts.append(alert)
        if changed:
            deps.store.append(
                config.ALERTS,
                {
                    "alert_id": new_id("a_"),
                    "issued_at": deps.now,
                    **{k: hazard[k] for k in ("rule_id", "metric", "level", "level_name", "title", "peak_value", "peak_time", "window_start", "window_end")},
                    "message_public": alert["messages"]["public"],
                    "message_sensitive_groups": alert["messages"]["sensitive_groups"],
                    "message_outdoor_workers": alert["messages"]["outdoor_workers"],
                    "text_source": sources[hazard["rule_id"]],
                    "status": "issued",
                    "run_id": deps.run_id,
                },
            )

    cleared = [rule for rule in {s.split(":")[0] for s in previous_signature} - {s.split(":")[0] for s in signature}]
    for rule_id in cleared:
        old = previous_alerts.get(rule_id, {})
        deps.store.append(
            config.ALERTS,
            {
                "alert_id": new_id("a_"), "issued_at": deps.now, "rule_id": rule_id,
                "metric": old.get("metric", ""), "level": old.get("level", 0),
                "level_name": old.get("level_name", ""), "title": old.get("title", rule_id),
                "text_source": "template", "status": "cleared", "run_id": deps.run_id,
            },
        )

    logger.info("%s: %s active hazard(s), %s new, %s cleared.", AGENT, len(hazards), len(new_alerts), len(cleared))
    return {
        "alerts": alerts,
        "new_alert": bool(new_alerts),
        "alert_signature": signature,
        "updates": {
            "last_alert_signature": signature,
            "last_alerts": [_to_jsonable(a) for a in alerts],
        },
    }
