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

ROOT = Path(__file__).resolve().parents[1]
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


