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


# =========================================================== agent activity tab
def render_alerts() -> None:
    state = data.read_state()
    alerts = state.get("last_alerts", [])
    st.subheader("Active alerts")
    if not state:
        st.caption("No agent state has been written yet.")
    elif not alerts:
        st.success("No weather hazards are forecast for the next 24 hours.")
    for alert in alerts:
        color = LEVEL_COLORS[alert["level"]]
        with st.container(border=True):
            st.markdown(f"<span style='color:{color};font-weight:700'>{alert['level_name'].upper()}</span> &nbsp; **{alert['title']}**"
                        f" &nbsp; <span style='color:{MUTED}'>{alert.get('summary', '')}</span>", unsafe_allow_html=True)
            columns = st.columns(3)
            for column, (label, key) in zip(columns, (("General public", "public"), ("Sensitive groups", "sensitive_groups"),
                                                      ("Outdoor workers", "outdoor_workers"))):
                column.markdown(f"**{label}**")
                column.write(alert["messages"][key])
            st.caption("Wording: " + ("language model" if alert.get("text_source") == "llm" else "rule-based template"))


def render_agent_activity() -> None:
    state = data.read_state()
    if state:
        stamp = lambda key: (local(pd.Series([pd.Timestamp(state[key])])).iloc[0].strftime("%d %b %H:%M") if state.get(key) else "never")
        cols = st.columns(5)
        cols[0].metric("Last agent run", stamp("last_run_at"))
        cols[1].metric("Forecast status", state.get("last_run_forecast_status", "n/a"))
        cols[2].metric("Last report", stamp("last_report_at"))
        cols[3].metric("Last drift check", stamp("last_drift_check_at"))
        cols[4].metric("Last retrain request", stamp("last_retrain_trigger_at"))
    render_alerts()

    alerts, error = data.read_table(config.ALERTS, days=30)
    notice(error)
    with st.expander("Alert history (30 days)"):
        if alerts.empty:
            st.caption("No alerts recorded.")
        else:
            history = alerts.sort_values("issued_at", ascending=False).assign(issued=lambda d: local(d["issued_at"]))
            st.dataframe(history[["issued", "title", "level_name", "status", "text_source", "message_public"]], hide_index=True, width="stretch")

    st.subheader("LLM calls")
    calls, error = data.read_table(config.AGENT_CALLS, days=30)
    notice(error)
    if calls.empty:
        st.caption("No LLM calls recorded yet.")
    else:
        ok = calls["status"] == "success"
        cols = st.columns(4)
        cols[0].metric("Calls (30 days)", len(calls))
        cols[1].metric("Success rate", f"{ok.mean():.0%}")
        cols[2].metric("Median latency", f"{calls.loc[ok, 'latency_ms'].median():.0f} ms" if ok.any() else "n/a")
        cols[3].metric("Failed calls", int((~ok).sum()))
        left, right = st.columns([1, 2])
        counts = calls.groupby(["agent", "status"]).size().reset_index(name="calls")
        left.plotly_chart(px.bar(counts, x="agent", y="calls", color="status", title="Calls by agent and status", height=300), width="stretch")
        calls = calls.sort_values("timestamp", ascending=False).assign(time=lambda d: local(d["timestamp"]))
        right.dataframe(calls[["time", "agent", "purpose", "model", "status", "latency_ms"]].head(100), hide_index=True, width="stretch", height=300)
        with st.expander("Inspect a call (full prompt and response)"):
            picked = st.selectbox("Call", calls.head(50).index, format_func=lambda i: f"{calls.loc[i, 'time']:%d %b %H:%M} · {calls.loc[i, 'agent']} · {calls.loc[i, 'status']}")
            st.text_area("Prompt", calls.loc[picked, "prompt"], height=200)
            st.text_area("Response", calls.loc[picked, "response"] or calls.loc[picked, "error_message"], height=160)

    st.subheader("Failed agent calls")
    failures, error = data.read_table(config.AGENT_FAILURES, days=30)
    notice(error)
    if failures.empty:
        st.success("No failed agent calls in the last 30 days.")
    else:
        failures = failures.sort_values("timestamp", ascending=False).assign(time=lambda d: local(d["timestamp"]))
        st.dataframe(failures[["time", "agent", "kind", "status", "fallback_used", "error_message"]], hide_index=True, width="stretch")


# ============================================================ drift & models tab
def render_drift_and_models() -> None:
    drift, error = data.read_table(config.DRIFT_LOG, days=30)
    notice(error)
    st.subheader("Drift monitoring")
    if drift.empty:
        st.caption("The Drift Agent has not logged a check yet (it runs every 6 hours).")
    else:
        drift = drift.assign(time=local(drift["checked_at"]))
        latest = drift[drift["checked_at"] == drift["checked_at"].max()]
        cols = st.columns(3)
        cols[0].metric("Checks in latest run", len(latest))
        cols[1].metric("Drifting right now", int(latest["drifted"].sum()))
        cols[2].metric("Drift events (30 days)", int(drift["drifted"].sum()))
        for drift_type, title in (("data", "Data drift: PSI of live inputs vs seasonal training reference"),
                                  ("model", "Model drift: recent error ÷ validation error")):
            subset = drift[drift["drift_type"] == drift_type]
            if subset.empty:
                continue
            plotted = subset.sort_values("time").assign(score=lambda d: d["score"].clip(lower=0.005))
            fig = px.line(plotted, x="time", y="score", color="metric", markers=True, title=title + " (log scale)", height=330, log_y=True)
            fig.add_hline(y=float(subset["threshold"].iloc[0]), line_dash="dash", line_color="#c5221f", annotation_text="threshold")
            st.plotly_chart(fig, width="stretch")
        events = drift[drift["drifted"] == 1].sort_values("time", ascending=False)
        st.markdown("**Drift events and actions taken**")
        if events.empty:
            st.success("No drift events in the last 30 days.")
        else:
            st.dataframe(events[["time", "metric", "drift_type", "score", "threshold", "action"]], hide_index=True, width="stretch")

    st.subheader("Models")
    champions, evaluations, error = data.model_tables()
    notice(error)
    if champions.empty:
        st.caption("No champion models promoted yet.")
    else:
        view = champions.assign(
            improvement_vs_persistence=lambda d: 1 - d["validation_primary_score"] / d["baseline_validation_primary_score"]
        )
        st.dataframe(view[["target", "algorithm", "model_registry_version", "validation_primary_score",
                           "baseline_validation_primary_score", "improvement_vs_persistence", "promoted_at"]]
                     .sort_values("target"), hide_index=True, width="stretch",
                     column_config={"improvement_vs_persistence": st.column_config.NumberColumn(format="percent")})
    if not evaluations.empty:
        with st.expander("All evaluated candidates"):
            wanted = ["target", "algorithm", "validation_primary_score", "beats_persistence", "promoted", "evaluated_at"]
            st.dataframe(evaluations[[c for c in wanted if c in evaluations]].sort_values(["target", "validation_primary_score"]),
                         hide_index=True, width="stretch")


# ===================================================================== EDA tab
def render_eda() -> None:
    st.caption("Exploratory analysis generated by `src/preprocessing/EDA.py`, run before modelling.")
    plots = sorted(data.EDA_PLOTS.glob("*.png")) if data.EDA_PLOTS.exists() else []
    if not plots:
        st.info("No EDA plots found in data/eda/plots. Run `python -m src.preprocessing.EDA` and commit the output.")
        return
    reports = data.EDA_REPORTS
    for name, label in (("dataset_overview.csv", "Dataset overview"), ("target_availability.csv", "Target availability"),
                        ("descriptive_statistics.csv", "Descriptive statistics")):
        if (reports / name).exists():
            with st.expander(label):
                st.dataframe(pd.read_csv(reports / name), hide_index=True, width="stretch")
    prefixes = ["aqi_mean", "temperature", "precipitation_probability", "precipitation", "humidity", "uv_index", "wind_speed", "wind_direction"]
    labels = {"aqi_mean": "AQI", "precipitation_probability": "Rain probability", "uv_index": "UV index"}
    choice = st.radio("Metric", prefixes + ["overview"], horizontal=True, format_func=lambda p: labels.get(p, p.replace("_", " ").capitalize()))
    if choice == "overview":
        files = [p for p in plots if not any(p.stem.startswith(x) for x in prefixes)]
    else:  # "precipitation_" must not swallow "precipitation_probability_"
        files = [p for p in plots if p.stem.startswith(choice + "_") and not (choice == "precipitation" and p.stem.startswith("precipitation_probability"))]
    for column, path in zip(st.columns(2) * ((len(files) + 1) // 2), files):
        column.image(str(path), caption=path.stem.replace("_", " "), width="stretch")


# ============================================================ explainability tab
def render_explainability() -> None:
    explanations, error = data.read_table(config.EXPLANATIONS, days=None)
    notice(error)
    if explanations.empty:
        st.info("No explanations yet. `python -m src.explainability.explain_models` runs after every training run.")
        return
    target = st.selectbox("Forecast target", sorted(explanations["target"].unique()), format_func=lambda t: config.METRICS[t]["label"])
    subset = explanations[explanations["target"] == target]
    st.caption(f"Explanations come from a Random Forest explainer fitted on the same features and labels as the production models "
               f"(training run {subset['training_run_id'].iloc[0]}). They show what drives this target in the data.")

    shap_global = subset[(subset["method"] == "shap") & (subset["kind"] == "global")].sort_values("value").tail(15)
    left, right = st.columns(2)
    left.plotly_chart(px.bar(shap_global, x="value", y="feature", orientation="h", height=460, color_discrete_sequence=[ACCENT],
                             title="SHAP: global importance (mean |SHAP|)"), width="stretch")
    for method, title in (("shap", "SHAP: why the latest forecast is what it is"), ("lime", "LIME: independent check on the same row")):
        local_rows = subset[(subset["method"] == method) & (subset["kind"] == "local")].sort_values("value")
        if local_rows.empty:
            continue
        fig = px.bar(local_rows, x="value", y="feature", orientation="h", height=300, title=title,
                     color=local_rows["value"] > 0, color_discrete_map={True: "#e8710a", False: ACCENT})
        fig.update_layout(showlegend=False)
        right.plotly_chart(fig, width="stretch")
    if target == "wind_direction":
        right.caption("Wind direction has two outputs (sin, cos), so only global importance is shown.")
    else:
        right.caption("Orange pushes the forecast up, teal pushes it down.")


# ===================================================================== layout
st.title("🌦️ AgentWeather · Karachi")
st.caption("Hourly 24-hour forecasts for AQI, temperature, precipitation, humidity, UV and wind, with autonomous alert, report and drift agents.")
tabs = st.tabs(["Forecast", "Agent activity", "Drift & models", "EDA", "Explainability"])
for tab, render in zip(tabs, (render_forecast, render_agent_activity, render_drift_and_models, render_eda, render_explainability)):
    with tab:
        render()
