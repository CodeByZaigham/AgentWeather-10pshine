"""Read-only data access for the Streamlit dashboard.

The dashboard never loads models or runs the pipeline. It only reads what the
agents and the training pipeline already wrote to Hopsworks, which keeps it well
inside the memory limits of free hosting (Streamlit Community Cloud, Hugging Face
Spaces). Every read is cached for a few minutes and every failure becomes an
empty DataFrame plus a message, so one unreachable table never blanks the page.

Local demo mode (no Hopsworks needed):
    AGENTWEATHER_STORE=local             read data/logs_local/*.jsonl
    AGENTWEATHER_LOCAL_ROOT=<folder>     optional, folder holding those files
    AGENTWEATHER_LOCAL_FEATURES=<file>   optional parquet of the feature table
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents import config  # noqa: E402
from src.agents.store import LedgerStore, utcnow  # noqa: E402
from src.preprocessing.target_engineering import wind_direction_degrees  # noqa: E402

EDA_PLOTS = ROOT / "data" / "eda" / "plots"
EDA_REPORTS = ROOT / "data" / "eda" / "reports"
CACHE_SECONDS = 300


def _export_secrets() -> None:
    """Streamlit Cloud keeps credentials in st.secrets; the project code reads os.environ."""
    for key in ("HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT"):
        if key not in os.environ:
            try:
                os.environ[key] = str(st.secrets[key])
            except Exception:  # no secrets file / key not set
                pass


@st.cache_resource(show_spinner=False)
def get_store() -> LedgerStore:
    _export_secrets()
    kwargs = {}
    if os.getenv("AGENTWEATHER_LOCAL_ROOT"):
        kwargs["local_root"] = Path(os.environ["AGENTWEATHER_LOCAL_ROOT"])
    return LedgerStore(os.getenv("AGENTWEATHER_STORE", "auto"), **kwargs)


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def read_table(table: str, days: int | None = 30) -> tuple[pd.DataFrame, str]:
    """Returns (rows, error message). The message is empty when the read worked."""
    try:
        since = None if days is None else utcnow() - pd.Timedelta(days=days)
        return get_store().read(table, since=since), ""
    except Exception as exc:  # noqa: BLE001
        return pd.DataFrame(), f"{type(exc).__name__}: {str(exc)[:200]}"


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def read_state() -> dict:
    try:
        return get_store().read_state()
    except Exception:  # noqa: BLE001
        return {}


def _hopsworks_group(name: str, version: int):
    _export_secrets()
    from src.feature_store.hopsworks_client import get_hopsworks_project

    return get_hopsworks_project().get_feature_store().get_feature_group(name=name, version=version)


@st.cache_data(ttl=CACHE_SECONDS * 2, show_spinner=False)
def recent_observations(hours: int = 96) -> tuple[pd.DataFrame, str]:
    """Observed values per metric (naive UTC index), used to overlay history on the forecast."""
    try:
        local = os.getenv("AGENTWEATHER_LOCAL_FEATURES")
        if local:
            frame = pd.read_parquet(local)
        else:
            from src.training.training_store import FEATURE_GROUP_NAME, FEATURE_GROUP_VERSION

            group = _hopsworks_group(FEATURE_GROUP_NAME, FEATURE_GROUP_VERSION)
            since = utcnow() - pd.Timedelta(hours=hours + 24)
            try:
                frame = group.select_all().filter(group.get_feature("timestamp") >= since).read()
            except Exception:  # filtered reads not supported: read everything
                frame = group.read()
        frame = frame.sort_values("timestamp").tail(hours).copy()
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_localize(None)
        observed = pd.DataFrame({"timestamp": frame["timestamp"]})
        for metric, spec in config.METRICS.items():
            if spec["source"]:
                observed[metric] = pd.to_numeric(frame[spec["source"]], errors="coerce").to_numpy()
        observed["wind_direction"] = np.asarray(wind_direction_degrees(frame["wind_sine"], frame["wind_cosine"]), dtype=float)
        return observed.set_index("timestamp"), ""
    except Exception as exc:  # noqa: BLE001
        return pd.DataFrame(), f"{type(exc).__name__}: {str(exc)[:200]}"


@st.cache_data(ttl=CACHE_SECONDS * 2, show_spinner=False)
def model_tables() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """(champions, evaluations, error). Evaluations are empty until persist_model_evaluations is enabled."""
    champions = evaluations = pd.DataFrame()
    errors = []
    for name, slot in (("karachi_model_champions", "champions"), ("karachi_model_evaluations", "evaluations")):
        try:
            frame = _hopsworks_group(name, 1).read()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name}: {type(exc).__name__}")
            continue
        if slot == "champions":
            champions = frame
        else:
            evaluations = frame
    return champions, evaluations, "; ".join(errors)
