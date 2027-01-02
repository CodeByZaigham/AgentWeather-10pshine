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


