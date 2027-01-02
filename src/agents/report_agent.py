"""Weather Report Agent: writes ONE news-style report from the forecast and alerts.

Runs
* daily   - the first hourly run at or after 06:00 Karachi time each local day;
* on a new alert - when the Alert Agent reports a hazard that was not active on
  the previous run (at most once every 3 hours, so a flickering alert cannot
  produce a report every hour).

The numbers in the report are computed here and handed to the LLM as facts; the
LLM only writes the prose. If the LLM fails or returns something unusable, the
same facts are turned into a report by `template_report()`.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.agents import config
from src.agents.alert_rules import local_label
from src.agents.state import AgentState, Deps
from src.agents.store import new_id

logger = logging.getLogger(__name__)
AGENT = "report_agent"
ALERT_REPORT_MIN_GAP_HOURS = 3

COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]

SYSTEM_PROMPT = (
    "You are a weather reporter for a Karachi news site. Write a news-style weather report for the next "
    "24 hours using ONLY the facts provided. Never invent numbers, places or times; times are Karachi time. "
    "Format: the first line must be 'HEADLINE: ' followed by a headline of at most 14 words. Then write 3 or 4 short "
    "paragraphs (about 180-250 words in total): overall picture with temperature and wind; rain and humidity; "
    "air quality and UV; finally safety advice that mentions every active alert. No bullet points, no markdown."
)

REPORT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Facts (JSON):\n{facts}"),
    ]
)


def compass(degrees: float) -> str:
    return COMPASS[int((degrees % 360) / 22.5 + 0.5) % 16]


def circular_mean(degrees) -> float:
    radians = np.radians(np.asarray(degrees, dtype=float))
    return float((np.degrees(np.arctan2(np.nanmean(np.sin(radians)), np.nanmean(np.cos(radians)))) + 360) % 360)


def summarize_forecast(wide: pd.DataFrame) -> dict:
    """Min / max / mean (and when the extreme happens) for each metric."""
    summary: dict[str, dict] = {}
    for metric in wide.columns:
        series = pd.to_numeric(wide[metric], errors="coerce").dropna()
        if series.empty:
            continue
        if metric == "wind_direction":
            summary[metric] = {"mean_direction": round(circular_mean(series), 0), "compass": compass(circular_mean(series))}
            continue
        summary[metric] = {
            "min": round(float(series.min()), 1),
            "max": round(float(series.max()), 1),
            "mean": round(float(series.mean()), 1),
            "total": round(float(series.sum()), 1) if metric == "precipitation" else None,
            "max_at": local_label(series.idxmax()),
            "min_at": local_label(series.idxmin()),
        }
    return summary


def _facts(summary: dict, alerts: list[dict], fallback_metrics: list[str]) -> dict:
    return {
        "city": config.CITY,
        "forecast": summary,
        "units": {m: s["unit"] for m, s in config.METRICS.items()},
        "active_alerts": [
            {"hazard": a["title"], "severity": a["level_name"], "peak": round(a["peak_value"], 1), "unit": a["unit"],
             "peak_time": local_label(a["peak_time"])}
            for a in alerts
        ],
        "metrics_without_trained_model": fallback_metrics,
    }


def template_report(summary: dict, alerts: list[dict]) -> tuple[str, str]:
    """Deterministic news-style report (the LLM fallback)."""
    t, h = summary.get("temperature"), summary.get("humidity")
    wind, direction = summary.get("wind_speed"), summary.get("wind_direction")
    rain, prob = summary.get("precipitation"), summary.get("rain_probability")
    aqi, uv = summary.get("aqi"), summary.get("uv_index")

    rainy = bool((rain and (rain["total"] or 0) >= 1) or (prob and prob["max"] >= 60))
    if alerts:
        headline = f"{alerts[0]['title']} for Karachi" + (f" as temperatures reach {t['max']:.0f}°C" if t else "")
    elif t:
        headline = f"Karachi to see highs of {t['max']:.0f}°C" + (" with rain possible" if rainy else " and mostly dry conditions")
    else:
        headline = "Karachi weather outlook for the next 24 hours"

    paragraphs = []
    if t:
        line = f"Temperatures in Karachi will range from {t['min']:.0f}°C to {t['max']:.0f}°C over the next 24 hours, peaking around {t['max_at']}."
        if wind and direction:
            line += f" Winds from the {direction['compass']} will average {wind['mean']:.0f} km/h, gusting to a forecast peak of {wind['max']:.0f} km/h."
        paragraphs.append(line)
    wet = []
    if rain:
        wet.append(f"{rain['total']:.1f} mm of rain is expected in total" if (rain["total"] or 0) >= 0.1 else "little or no rain is expected")
    if prob:
        wet.append(f"the chance of rain peaks at {prob['max']:.0f}%")
    if h:
        wet.append(f"humidity will stay between {h['min']:.0f}% and {h['max']:.0f}%")
    if wet:
        paragraphs.append("For the day ahead, " + ", while ".join(wet) + ".")
    air = []
    if aqi:
        air.append(f"Air quality is forecast to reach an AQI of {aqi['max']:.0f} around {aqi['max_at']}")
    if uv:
        air.append(f"the UV index will peak at {uv['max']:.0f} around {uv['max_at']}")
    if air:
        paragraphs.append("; ".join(air) + ".")
    if alerts:
        paragraphs.append("Active alerts: " + " ".join(a["summary"] for a in alerts))
    else:
        paragraphs.append("No weather hazards are forecast at this time. Residents should still drink water and use sun protection during the day.")
    return headline, "\n\n".join(paragraphs)


def _validator(text: str) -> tuple[bool, str]:
    first, _, body = text.partition("\n")
    if not first.upper().startswith("HEADLINE:") or len(first) < 15:
        return False, "First line must start with 'HEADLINE:'."
    if not 400 <= len(body.strip()) <= 3000:
        return False, f"Report body has {len(body.strip())} characters; expected 400-3000."
    return True, ""


def report_trigger(state: AgentState, deps: Deps) -> str | None:
    """Return why a report is due now ('manual' | 'new_alert' | 'daily') or None."""
    if state.get("forecast_status") != "ok":
        return None
    if deps.force_report:
        return "manual"
    persisted = state.get("persisted", {})
    last = persisted.get("last_report_at")
    last_ts = pd.Timestamp(last) if last else None

    if state.get("new_alert") and (last_ts is None or deps.now - last_ts >= pd.Timedelta(hours=ALERT_REPORT_MIN_GAP_HOURS)):
        return "new_alert"
    local_now = deps.now.tz_localize("UTC").tz_convert(config.LOCAL_TIMEZONE)
    if local_now.hour >= config.DAILY_REPORT_LOCAL_HOUR:
        if last_ts is None:
            return "daily"
        last_local = last_ts.tz_localize("UTC").tz_convert(config.LOCAL_TIMEZONE)
        if last_local.date() < local_now.date():
            return "daily"
    return None


def run(state: AgentState, deps: Deps) -> dict:
    trigger = state.get("report_trigger") or report_trigger(state, deps) or "manual"
    summary = summarize_forecast(state["forecast"])
    alerts = state.get("alerts", [])
    fallback_metrics = [m for m, info in state.get("forecast_meta", {}).get("models", {}).items() if info["source"] != "champion"]

    result = deps.llm.invoke(
        agent=AGENT,
        purpose=f"weather_report:{trigger}",
        prompt=REPORT_PROMPT,
        inputs={"facts": json.dumps(_facts(summary, alerts, fallback_metrics), indent=1)},
        parser=StrOutputParser(),
        validator=_validator,
        temperature=0.4,
        max_tokens=900,
    )
    if result.ok:
        first, _, body = result.value.partition("\n")
        headline, body, source, model = first.split(":", 1)[1].strip().strip("*# "), body.strip(), "llm", result.model
    else:
        logger.warning("%s: using template report (%s).", AGENT, result.status)
        headline, body = template_report(summary, alerts)
        source, model = "template", ""

    report = {
        "report_id": new_id("r_"),
        "generated_at": deps.now,
        "trigger": trigger,
        "headline": headline,
        "body": body,
        "text_source": source,
        "model": model,
        "alert_count": len(alerts),
        "run_id": deps.run_id,
    }
    deps.store.append(config.REPORTS, report)
    return {"report": {**report, "generated_at": str(deps.now)}, "updates": {"last_report_at": str(deps.now)}}
