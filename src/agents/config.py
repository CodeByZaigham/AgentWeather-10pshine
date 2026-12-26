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


METRICS: dict[str, dict] = {
    "aqi": {"label": "AQI (US)", "unit": "AQI", "source": "aqi_mean", "lo": 0.0, "hi": 500.0},
    "temperature": {"label": "Temperature", "unit": "°C", "source": "temperature", "lo": -10.0, "hi": 55.0},
    "precipitation": {"label": "Precipitation", "unit": "mm", "source": "precipitation", "lo": 0.0, "hi": None},
    "rain_probability": {"label": "Rain probability", "unit": "%", "source": "precipitation_probability", "lo": 0.0, "hi": 100.0},
    "humidity": {"label": "Humidity", "unit": "%", "source": "humidity", "lo": 0.0, "hi": 100.0},
    "uv_index": {"label": "UV index", "unit": "", "source": "uv_index", "lo": 0.0, "hi": 16.0},
    "wind_speed": {"label": "Wind speed", "unit": "km/h", "source": "wind_speed", "lo": 0.0, "hi": None},
    "wind_direction": {"label": "Wind direction", "unit": "°", "source": None, "lo": None, "hi": None},
}

# Drift thresholds
DATA_DRIFT_WINDOW_HOURS = 7 * 24      # "live" window compared with the reference
DATA_DRIFT_PSI_THRESHOLD = 0.25       # PSI > 0.25 is the conventional "significant shift"
DATA_DRIFT_REFERENCE_GAP_DAYS = 30    # reference = history older than this
DATA_DRIFT_SEASON_WINDOW_DAYS = 21    # +/- days around today's day-of-year
DATA_DRIFT_MIN_REFERENCE_ROWS = 200
MODEL_DRIFT_WINDOW_HOURS = 7 * 24
MODEL_DRIFT_RATIO_THRESHOLD = 1.5     # recent error > 1.5 x validation error
MODEL_DRIFT_MIN_SAMPLES = 24
DRIFT_CHECK_EVERY_HOURS = 6
RETRAIN_COOLDOWN_HOURS = 24           # never trigger two drift retrains inside this window

# Report schedule
DAILY_REPORT_LOCAL_HOUR = 6           # first run at/after 06:00 Karachi time each day

# LLM (Groq)
# Tried in order. Override with GROQ_MODELS="model_a,model_b".
DEFAULT_GROQ_MODELS = ["llama-3.3-70b-versatile", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]
LLM_TIMEOUT_SECONDS = 25
LLM_ATTEMPTS_PER_MODEL = 2            # same-model attempts (LangChain with_retry) before the next model
LLM_RETRY_INITIAL_SECONDS = 1.0       # exponential back-off with jitter between those attempts
LLM_RETRY_MAX_SECONDS = 6.0
LLM_TOTAL_BUDGET_SECONDS = 90


# you can configure your own list of groq models in env
def groq_models() -> list[str]:
    configured = os.getenv("GROQ_MODELS", "")
    models = [m.strip() for m in configured.split(",") if m.strip()]
    return models or list(DEFAULT_GROQ_MODELS)

