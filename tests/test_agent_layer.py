"""Offline tests for the agent layer: no Hopsworks, no network, no real LLM.

Run with:   pytest tests/test_agent_layer.py -q
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import httpx
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer

from src.agents import config
from src.agents.alert_rules import evaluate_hazards, heat_index_celsius
from src.agents.drift import data_drift_events, model_drift_events, population_stability_index
from src.agents.forecasting import make_forecast
from src.agents.graph import run_graph
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.agents.llm import LLMClient
from src.agents.state import Deps
from src.agents.store import LedgerStore, coerce, utcnow

NOW = pd.Timestamp("2026-12-23 20:30")  # 01:30 Karachi time: before the 06:00 daily report


# ----------------------------------------------------------------- helpers
def make_features(hours=24 * 500, end=None, hot=False, shift_live=0.0) -> pd.DataFrame:
    end = end or NOW.floor("h") - pd.Timedelta(hours=1)
    ts = pd.date_range(end=end, periods=hours, freq="h", tz="UTC").as_unit("us")
    h = np.arange(hours)
    rng = np.random.default_rng(0)
    temperature = 23 + 5 * np.sin(2 * np.pi * (h % 24 - 8) / 24) + rng.normal(0, 0.5, hours)
    if hot:
        temperature[-48:] += 18
    temperature[-24 * 7:] += shift_live
    angle = np.radians(rng.uniform(200, 260, hours))
    frame = pd.DataFrame(
        {
            "timestamp": ts,
            "city": config.CITY,
            "temperature": temperature,
            "humidity": np.clip(60 + rng.normal(0, 8, hours), 5, 100),
            "precipitation": np.where(rng.random(hours) < 0.03, rng.exponential(2, hours), 0.0),
            "precipitation_probability": np.clip(rng.normal(15, 10, hours), 0, 100),
            "uv_index": np.clip(5 * np.sin(2 * np.pi * (h % 24 - 6) / 24), 0, None),
            "wind_speed": np.clip(rng.normal(18, 5, hours), 0, None),
            "wind_sine": np.sin(angle),
            "wind_cosine": np.cos(angle),
            "aqi_mean": np.nan,
        }
    )
    frame.loc[frame.index[-100:], "aqi_mean"] = 60.0
    return frame


class FakeResponse:
    def __init__(self, status=200, content="", headers=None):
        self.status, self.content, self.headers = status, content, headers or {}


class FakeSession:
    """A fake Groq server: an httpx client whose transport plays back a list of responses.

    ChatGroq talks to it through the real Groq SDK, so status codes become the real
    `groq.RateLimitError`, `groq.InternalServerError`, ... exceptions. A plan item can also be
    an exception instance (e.g. httpx.ConnectError) to simulate a network failure.
    """

    def __init__(self, plan):
        self.plan, self.calls, self.requests = list(plan), [], []
        self.client = httpx.Client(transport=httpx.MockTransport(self._handle))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        self.calls.append(payload["model"])
        self.requests.append(payload)
        item = self.respond(payload) if not self.plan else self.plan.pop(0)
        if isinstance(item, Exception):
            raise item
        if item.status != 200:
            return httpx.Response(item.status, text=item.content, headers=item.headers)
        body = {
            "id": "chatcmpl-test", "object": "chat.completion", "created": 1, "model": payload["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": item.content}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        return httpx.Response(200, json=body)

    def respond(self, payload):
        return FakeResponse(500, "exhausted")


def smart_session():
    """Returns valid alert JSON or a valid report depending on what is asked."""

    class Smart(FakeSession):
        def respond(self, payload):
            user = payload["messages"][1]["content"]
            if "Hazards in the 24-hour forecast" in user:
                hazards = [h["rule_id"] for h in json.loads(user.split("forecast:\n", 1)[1])]
                body = {"alerts": [{"rule_id": r, "public": "LLM public message for " + r,
                                    "sensitive_groups": "LLM sensitive message for " + r,
                                    "outdoor_workers": "LLM worker message for " + r} for r in hazards]}
                return FakeResponse(200, json.dumps(body))
            return FakeResponse(200, "HEADLINE: Karachi braces for a scorching day\n" + ("Temperatures will climb sharply. " * 20))

    return Smart([])


def make_deps(tmp_path, features, *, session=None, api_key="key", engine=None, now=NOW, **kwargs):
    store = LedgerStore("local", fallback_root=tmp_path / "fallback", local_root=tmp_path / "local")
    llm = LLMClient(store, "run-test", api_key=api_key, models=["m1", "m2"], http_client=(session or smart_session()).client, retry_wait=False)
    calls = {"dispatch": [], "notify": []}
    deps = Deps(
        store=store, llm=llm, run_id="run-test", now=now,
        load_features=lambda: features, engine=engine,
        validation_scores=kwargs.pop("validation_scores", lambda: {}),
        notify_team=lambda t, b: calls["notify"].append(t) or "logged_only",
        dispatch_retraining=lambda r: calls["dispatch"].append(r) or "retraining_triggered",
        **kwargs,
    )
    return deps, calls


# ------------------------------------------------------------------- store
def test_coerce_fills_missing_columns_with_stable_types():
    frame = coerce(config.AGENT_FAILURES, [{"failure_id": "x", "timestamp": "2026-12-23T10:00:00Z"}])
    assert list(frame.columns) == list(config.TABLES[config.AGENT_FAILURES]["schema"])
    assert frame["error_message"].tolist() == [""]
    assert str(frame["timestamp"].dtype) == "datetime64[us]"


def test_local_store_round_trip_and_state(tmp_path):
    store = LedgerStore("local", fallback_root=tmp_path / "f", local_root=tmp_path / "l")
    store.write_state({"a": {"x": 1}, "b": [1, 2]})
    store.flush()
    store.write_state({"a": {"x": 2}})
    store.flush()
    assert store.read_state() == {"a": {"x": 2}, "b": [1, 2]}


def test_failed_write_spills_to_disk_and_is_replayed(tmp_path):
    store = LedgerStore("local", fallback_root=tmp_path / "f", local_root=tmp_path / "l")
    store.append(config.AGENT_STATE, {"key": "k", "value_json": "1", "updated_at": utcnow()})
    good_insert = store.backend.insert
    store.backend.insert = lambda *a, **k: (_ for _ in ()).throw(OSError("HopsFS down"))
    outcome = store.flush()
    assert "spilled" in outcome[config.AGENT_STATE]
    assert list((tmp_path / "f" / config.AGENT_STATE).glob("*.jsonl"))
    store.backend.insert = good_insert
    assert store.replay_fallback() == 1
    assert store.read_state() == {"k": 1}
    assert not list((tmp_path / "f" / config.AGENT_STATE).glob("*.jsonl"))


# --------------------------------------------------------------------- LLM
PROMPT = ChatPromptTemplate.from_messages([("system", "You are terse. Reply {{like: this}}."), ("human", "Say {word}.")])


def make_llm(tmp_path, session, models=("m1", "m2"), api_key="k"):
    store = LedgerStore("local", fallback_root=tmp_path / "f", local_root=tmp_path / "l")
    return store, LLMClient(store, "r", api_key=api_key, models=list(models), http_client=session.client, retry_wait=False)


def ask(llm, **kwargs):
    return llm.invoke(agent="t", purpose="p", prompt=PROMPT, inputs={"word": "hello"}, parser=StrOutputParser(), **kwargs)


