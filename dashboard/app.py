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


# ================================================================ forecast tab
def forecast_figure(metric: str, forecast: pd.DataFrame, observed: pd.DataFrame, fallback: bool) -> go.Figure:
    spec = config.METRICS[metric]
    rows = forecast[forecast["metric"] == metric].sort_values("forecast_timestamp")
    x = local(rows["forecast_timestamp"])
    fig = make_subplots(specs=[[{"secondary_y": metric == "precipitation"}]])

    if not observed.empty and metric in observed:
        past = observed[metric].dropna().tail(48)
        fig.add_trace(go.Scatter(x=local(pd.Series(past.index)), y=past.values, name="Observed",
                                 line=dict(color=MUTED, dash="dot", width=1.6)))

    if metric == "precipitation":
        fig.add_trace(go.Bar(x=x, y=rows["value"], name="Rain (mm)", marker_color=ACCENT, opacity=0.85))
        prob = forecast[forecast["metric"] == "rain_probability"].sort_values("forecast_timestamp")
        fig.add_trace(go.Scatter(x=local(prob["forecast_timestamp"]), y=prob["value"], name="Rain probability (%)",
                                 line=dict(color="#6741d9", width=2)), secondary_y=True)
        fig.update_yaxes(title_text="mm", secondary_y=False, rangemode="tozero")
        fig.update_yaxes(title_text="%", secondary_y=True, range=[0, 100])
    else:
        fig.add_trace(go.Scatter(x=x, y=rows["value"], name="Forecast", mode="lines+markers",
                                 line=dict(color=ACCENT, width=2.4), marker=dict(size=5)))
        if metric == "wind_speed":
            direction = forecast[forecast["metric"] == "wind_direction"].sort_values("forecast_timestamp")
            fig.add_trace(go.Scatter(
                x=local(direction["forecast_timestamp"]), y=[rows["value"].max() * 1.12] * len(direction), mode="markers",
                marker=dict(symbol="arrow", size=11, color="#495057", angle=((direction["value"] + 180) % 360).to_numpy()),
                name="Wind blows toward", text=[f"from {compass(v)} ({v:.0f}°)" for v in direction["value"]],
                hovertemplate="%{text}<extra></extra>"))
        fig.update_yaxes(title_text=spec["unit"])
    title = spec["label"] + (" · 24h persistence baseline" if fallback else "")
    fig.update_layout(title=dict(text=title, font=dict(size=15)), height=300, margin=dict(l=10, r=10, t=44, b=10),
                      legend=dict(orientation="h", y=-0.18), hovermode="x unified")
    return fig


