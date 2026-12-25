from __future__ import annotations

import os

CITY = "Karachi"
LOCAL_TIMEZONE = "Asia/Karachi"
HORIZON_HOURS = 24


# Hopsworks Feature Groups written by the agent layer
FORECAST_LEDGER = "karachi_forecast_ledger"
AGENT_CALLS = "karachi_agent_calls"
AGENT_FAILURES = "karachi_agent_failures"
DRIFT_LOG = "karachi_drift_log"
ALERTS = "karachi_alerts"
REPORTS = "karachi_weather_reports"
AGENT_STATE = "karachi_agent_state"
EXPLANATIONS = "karachi_explanations"
TABLE_VERSION = 1

# column -> "str" | "float" | "int" | "ts"   ("ts" = UTC, timezone-naive)
TABLES: dict[str, dict] = {
    FORECAST_LEDGER: {
        "primary_key": ["issued_at", "metric", "forecast_timestamp"],
        "event_time": "issued_at",
        "description": "Every 24h-ahead forecast issued by the Forecast Agent (long format).",
        "schema": {
            "issued_at": "ts",
            "forecast_timestamp": "ts",
            "origin_timestamp": "ts",
            "metric": "str",
            "value": "float",
            "unit": "str",
            "lead_hours": "int",
            "algorithm": "str",
            "model_name": "str",
            "model_version": "int",
            "source": "str",  # champion | persistence_fallback
            "run_id": "str",
        },
    },
    AGENT_CALLS: {
        "primary_key": ["call_id"],
        "event_time": "timestamp",
        "description": "Every LLM call: prompt, response, latency and status.",
        "schema": {
            "call_id": "str",
            "timestamp": "ts",
            "agent": "str",
            "purpose": "str",
            "model": "str",
            "attempt": "int",
            "prompt": "str",
            "response": "str",
            "latency_ms": "int",
            "status": "str",
            "error_message": "str",
            "run_id": "str",
        },
    },
    AGENT_FAILURES: {
        "primary_key": ["failure_id"],
        "event_time": "timestamp",
        "description": "Failed LLM calls and agent-node exceptions.",
        "schema": {
            "failure_id": "str",
            "timestamp": "ts",
            "agent": "str",
            "kind": "str",  # llm_call | node_exception
            "status": "str",
            "error_message": "str",
            "fallback_used": "str",
            "run_id": "str",
        },
    },
    DRIFT_LOG: {
        "primary_key": ["checked_at", "metric", "drift_type"],
        "event_time": "checked_at",
        "description": "Every drift check: score, threshold and the action taken.",
        "schema": {
            "checked_at": "ts",
            "metric": "str",
            "drift_type": "str",  # data | model
            "score": "float",
            "threshold": "float",
            "drifted": "int",
            "action": "str",
            "details_json": "str",
            "run_id": "str",
        },
    },
    ALERTS: {
        "primary_key": ["alert_id"],
        "event_time": "issued_at",
        "description": "Rule-based hazard alerts with public / sensitive / worker messages.",
        "schema": {
            "alert_id": "str",
            "issued_at": "ts",
            "rule_id": "str",
            "metric": "str",
            "level": "int",
            "level_name": "str",
            "title": "str",
            "peak_value": "float",
            "peak_time": "ts",
            "window_start": "ts",
            "window_end": "ts",
            "message_public": "str",
            "message_sensitive_groups": "str",
            "message_outdoor_workers": "str",
            "text_source": "str",  # llm | template
            "status": "str",  # issued | cleared
            "run_id": "str",
        },
    },
    REPORTS: {
        "primary_key": ["report_id"],
        "event_time": "generated_at",
        "description": "News-style weather reports.",
        "schema": {
            "report_id": "str",
            "generated_at": "ts",
            "trigger": "str",  # daily | new_alert | manual
            "headline": "str",
            "body": "str",
            "text_source": "str",  # llm | template
            "model": "str",
            "alert_count": "int",
            "run_id": "str",
        },
    },
    AGENT_STATE: {
        "primary_key": ["key"],
        "event_time": "updated_at",
        "description": "Key/value state shared by the agents between runs.",
        "schema": {"key": "str", "value_json": "str", "updated_at": "ts"},
    },
    EXPLANATIONS: {
        "primary_key": ["target", "method", "kind", "feature"],
        "event_time": "computed_at",
        "description": "SHAP / LIME feature attributions per forecast target.",
        "schema": {
            "target": "str",
            "method": "str",  # shap | lime
            "kind": "str",  # global | local
            "feature": "str",
            "value": "float",
            "rank": "int",
            "computed_at": "ts",
            "training_run_id": "str",
            "n_samples": "int",
        },
    },
}


