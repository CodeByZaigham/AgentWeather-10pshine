"""AgentWeather dashboard (Streamlit).

    streamlit run dashboard/app.py

Tabs: Forecast + news report | Agent activity (alerts, LLM calls, failures) |
Drift & models | EDA | Explainability (SHAP / LIME).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import data_access as data
from src.agents import config
from src.agents.report_agent import circular_mean, compass
from src.agents.store import utcnow

st.set_page_config(page_title="AgentWeather · Karachi", page_icon="🌦️", layout="wide")

LEVEL_COLORS = {1: "#d9a400", 2: "#e8710a", 3: "#c5221f"}
LEVEL_NAMES = {1: "Advisory", 2: "Warning", 3: "Danger"}
ACCENT, MUTED = "#0b7285", "#8a94a0"


def local(series: pd.Series) -> pd.Series:
    """Naive-UTC timestamps -> Karachi wall-clock time, for display only."""
    stamps = pd.to_datetime(series)
    return stamps.dt.tz_localize("UTC").dt.tz_convert(config.LOCAL_TIMEZONE).dt.tz_localize(None)


def notice(message: str) -> None:
    if message:
        st.caption(f"⚠️ Could not read some data: {message}")


