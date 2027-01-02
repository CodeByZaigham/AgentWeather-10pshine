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

