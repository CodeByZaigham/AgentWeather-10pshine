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


def render_forecast() -> None:
    ledger, error = data.read_table(config.FORECAST_LEDGER, days=3)
    notice(error)
    if ledger.empty:
        st.info("No forecasts yet. The Forecast Agent writes one every hour.")
        return
    issued = ledger["issued_at"].max()
    current = ledger[ledger["issued_at"] == issued]
    observed, obs_error = data.recent_observations()
    notice(obs_error)

    fallback = set(current.loc[current["source"] != "champion", "metric"])
    age = (utcnow() - issued) / pd.Timedelta(hours=1)
    st.caption(f"Forecast issued {local(pd.Series([issued])).iloc[0]:%a %d %b %H:%M} Karachi time ({age:.1f} h ago) · "
               f"covers the next 24 hours · {len(set(current['metric'])) - len(fallback)} of "
               f"{len(set(current['metric']))} metrics from trained models"
               + (f" · baseline only: {', '.join(sorted(fallback))}" if fallback else ""))

    # --- news report
    reports, error = data.read_table(config.REPORTS, days=14)
    notice(error)
    with st.container(border=True):
        if reports.empty:
            st.write("The first weather report is written at 06:00 Karachi time or when an alert appears.")
        else:
            latest = reports.sort_values("generated_at").iloc[-1]
            st.markdown(f"### {latest['headline']}")
            st.write(latest["body"])
            st.caption(f"Written {local(pd.Series([latest['generated_at']])).iloc[0]:%a %H:%M} · trigger: {latest['trigger']} · "
                       f"{'language model ' + latest['model'] if latest['text_source'] == 'llm' else 'template fallback (LLM unavailable)'}")

    # --- headline numbers
    def values(metric): return current.loc[current["metric"] == metric, "value"]
    cards = st.columns(6)
    cards[0].metric("AQI (peak)", f"{values('aqi').max():.0f}" if not values("aqi").empty else "n/a")
    cards[1].metric("Temperature", f"{values('temperature').min():.0f}–{values('temperature').max():.0f} °C")
    cards[2].metric("Rain total", f"{values('precipitation').sum():.1f} mm", help=f"Highest rain chance {values('rain_probability').max():.0f}%")
    cards[3].metric("Humidity (avg)", f"{values('humidity').mean():.0f} %")
    cards[4].metric("UV index (peak)", f"{values('uv_index').max():.0f}")
    cards[5].metric("Wind (peak)", f"{values('wind_speed').max():.0f} km/h",
                    help=f"Mostly from the {compass(circular_mean(values('wind_direction')))}")

    # --- charts
    layout = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed"]
    for start in range(0, 6, 3):
        for column, metric in zip(st.columns(3), layout[start:start + 3]):
            if metric in set(current["metric"]):
                column.plotly_chart(forecast_figure(metric, current, observed, metric in fallback), width="stretch")
            else:
                column.info(f"No {config.METRICS[metric]['label']} forecast available.")


