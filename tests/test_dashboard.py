"""Smoke test: the dashboard renders every tab from a locally seeded store.

Run with:   pytest tests/test_dashboard.py -q
(needs streamlit and plotly; skipped otherwise)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src.agents import config  # noqa: E402
from src.agents.graph import run_graph  # noqa: E402
from tests.test_agent_layer import FakeResponse, FakeSession, make_deps, make_features  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")


def seed(tmp_path, monkeypatch, *, llm_down=False):
    now = pd.Timestamp.now("UTC").tz_localize(None).floor("h") + pd.Timedelta(minutes=30)
    features = make_features(hot=True, end=now.floor("h") - pd.Timedelta(hours=1))
    session = FakeSession([FakeResponse(503, "down")] * 50) if llm_down else None
    deps, _ = make_deps(tmp_path, features, session=session, now=now)
    run_graph(deps)
    parquet = tmp_path / "features.parquet"
    features.to_parquet(parquet)
    monkeypatch.setenv("AGENTWEATHER_STORE", "local")
    monkeypatch.setenv("AGENTWEATHER_LOCAL_ROOT", str(tmp_path / "local"))
    monkeypatch.setenv("AGENTWEATHER_LOCAL_FEATURES", str(parquet))
    return deps


def run_app():
    import streamlit as st

    st.cache_data.clear()  # each test has its own store
    st.cache_resource.clear()
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    return app


def test_dashboard_renders_with_llm_output(tmp_path, monkeypatch):
    seed(tmp_path, monkeypatch)
    app = run_app()
    assert not app.exception, [e.value for e in app.exception]
    assert len(app.tabs) == 5
    assert any("braces" in m.value for m in app.markdown)  # the LLM headline
    assert len(app.metric) >= 6


def test_dashboard_shows_failed_calls_when_llm_is_down(tmp_path, monkeypatch):
    seed(tmp_path, monkeypatch, llm_down=True)
    app = run_app()
    assert not app.exception, [e.value for e in app.exception]
    assert any("template fallback" in c.value for c in app.caption)


def test_dashboard_with_empty_store_does_not_crash(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTWEATHER_STORE", "local")
    monkeypatch.setenv("AGENTWEATHER_LOCAL_ROOT", str(tmp_path / "empty"))
    app = run_app()
    assert not app.exception, [e.value for e in app.exception]
