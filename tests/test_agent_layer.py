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


def test_llm_retries_then_falls_over_to_next_model(tmp_path):
    session = FakeSession([FakeResponse(429, "slow down"), FakeResponse(500, "boom"), FakeResponse(200, "hello")])
    store, llm = make_llm(tmp_path, session)
    result = ask(llm)
    assert result.ok and result.value == "hello" and result.model == "m2" and result.attempts == 3
    assert session.calls == ["m1", "m2", "m2"]   # 429: straight to the next model; 500: same model again
    store.flush()
    calls, failures = store.read(config.AGENT_CALLS), store.read(config.AGENT_FAILURES)
    assert sorted(calls["status"]) == ["rate_limited", "server_error", "success"]
    assert len(failures) == 2


def test_llm_prompt_template_is_rendered_and_logged(tmp_path):
    session = FakeSession([FakeResponse(200, "hello")])
    store, llm = make_llm(tmp_path, session)
    assert ask(llm).ok
    system, human = session.requests[0]["messages"]
    assert system["content"] == "You are terse. Reply {like: this}." and human["content"] == "Say hello."
    store.flush()
    row = store.read(config.AGENT_CALLS).iloc[0]
    assert "[human]\nSay hello." in row["prompt"] and row["response"] == "hello" and row["latency_ms"] >= 0


def test_llm_json_mode_sends_response_format_and_parses(tmp_path):
    from langchain_core.output_parsers import JsonOutputParser

    session = FakeSession([FakeResponse(200, "```json\n{\"a\": 1}\n```")])
    store, llm = make_llm(tmp_path, session)
    result = llm.invoke(agent="t", purpose="p", prompt=PROMPT, inputs={"word": "x"}, parser=JsonOutputParser(), json_mode=True)
    assert result.ok and result.value == {"a": 1}
    assert session.requests[0]["response_format"] == {"type": "json_object"}


def test_llm_auth_error_stops_immediately_and_never_raises(tmp_path):
    session = FakeSession([FakeResponse(401, "bad key")])
    store, llm = make_llm(tmp_path, session, models=("m1", "m2", "m3"))
    result = ask(llm)
    assert not result.ok and result.status == "auth_error" and len(session.calls) == 1
    store.flush()
    assert store.read(config.AGENT_CALLS)["status"].tolist() == ["auth_error"]


def test_llm_network_error_is_retried(tmp_path):
    session = FakeSession([httpx.ConnectError("no route"), FakeResponse(200, "hello")])
    store, llm = make_llm(tmp_path, session, models=("m1",))
    result = ask(llm)
    assert result.ok and session.calls == ["m1", "m1"]
    store.flush()
    assert sorted(store.read(config.AGENT_CALLS)["status"]) == ["connection_error", "success"]


def test_llm_invalid_output_counts_as_failure(tmp_path):
    session = FakeSession([FakeResponse(200, "not json")] * 4)
    store, llm = make_llm(tmp_path, session)
    result = ask(llm, validator=lambda value: (False, "nope"))
    assert not result.ok and result.status == "invalid_output" and len(session.calls) == 4
    store.flush()
    calls = store.read(config.AGENT_CALLS)
    assert set(calls["status"]) == {"invalid_output"} and set(calls["error_message"].str.contains("nope")) == {True}


def test_llm_empty_reply_is_a_failure(tmp_path):
    session = FakeSession([FakeResponse(200, "  ")] * 2)
    store, llm = make_llm(tmp_path, session, models=("m1",))
    result = ask(llm)
    assert not result.ok and result.status == "empty_response"


def test_llm_budget_exhausted_stops_without_calling(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LLM_TOTAL_BUDGET_SECONDS", -1)
    session = FakeSession([FakeResponse(200, "hello")])
    store, llm = make_llm(tmp_path, session)
    result = ask(llm)
    assert not result.ok and result.status == "budget_exhausted" and session.calls == []


def test_llm_without_key_is_logged_as_failure(tmp_path):
    store, llm = make_llm(tmp_path, FakeSession([]), api_key="")
    assert not ask(llm).ok
    store.flush()
    assert store.read(config.AGENT_FAILURES)["status"].tolist() == ["missing_api_key"]


# ------------------------------------------------------------- alert rules
def test_heat_index_matches_nws_table():
    # NWS chart: 95 F (35 C) at 60 % RH feels like about 114 F (45.5 C)
    assert heat_index_celsius(np.array([35.0]), np.array([60.0]))[0] == pytest.approx(45.5, abs=1.0)
    assert heat_index_celsius(np.array([20.0]), np.array([50.0]))[0] == pytest.approx(20.0, abs=0.5)


def test_hazard_levels_and_windows():
    index = pd.date_range("2026-12-24 00:00", periods=24, freq="h")
    wide = pd.DataFrame(
        {"temperature": 30.0, "humidity": 50.0, "precipitation": 0.0, "rain_probability": 10.0,
         "uv_index": 1.0, "wind_speed": 10.0, "wind_direction": 200.0, "aqi": 60.0}, index=index)
    assert evaluate_hazards(wide) == []

    wide.loc[index[14], ["temperature", "uv_index", "aqi"]] = [43.0, 9.0, 160.0]
    wide.loc[index[5:8], "precipitation"] = 12.0           # 36 mm in total
    found = {h["rule_id"]: h for h in evaluate_hazards(wide)}
    assert found["heat_high"]["level"] == 2 and found["heat_high"]["peak_time"] == index[14]
    assert found["uv_high"]["level"] == 2
    assert found["aqi_high"]["level"] == 2
    assert found["rain_rate_high"]["level"] == 1 and found["rain_total_24h"]["level"] == 1


def test_wind_shift_needs_strong_wind():
    index = pd.date_range("2026-12-24 00:00", periods=12, freq="h")
    wide = pd.DataFrame({"wind_speed": 45.0, "wind_direction": [200.0] * 6 + [300.0] * 6}, index=index)
    assert any(h["rule_id"] == "wind_shift" for h in evaluate_hazards(wide))
    wide["wind_speed"] = 10.0
    assert not any(h["rule_id"] == "wind_shift" for h in evaluate_hazards(wide))


# -------------------------------------------------------------------- drift
def test_psi_separates_shifted_from_same_distribution():
    rng = np.random.default_rng(1)
    reference = rng.normal(0, 1, 5000)
    assert population_stability_index(reference, rng.normal(0, 1, 500)) < 0.1
    assert population_stability_index(reference, rng.normal(2, 1, 500)) > 0.25


def test_data_drift_flags_only_the_shifted_metric():
    clean = {e["metric"]: e for e in data_drift_events(make_features())}
    assert not clean["temperature"]["drifted"]
    drifted = {e["metric"]: e for e in data_drift_events(make_features(shift_live=9.0))}
    assert drifted["temperature"]["drifted"] and not drifted["humidity"]["drifted"]


def test_model_drift_compares_recent_error_with_validation_error():
    features = make_features()
    latest = features["timestamp"].max().tz_localize(None)
    times = pd.date_range(end=latest, periods=72, freq="h")
    actual = features.set_index(features["timestamp"].dt.tz_localize(None)).loc[times, "temperature"]

    def ledger(error):
        return pd.DataFrame({"issued_at": times - pd.Timedelta(hours=24), "forecast_timestamp": times,
                             "metric": "temperature", "value": actual.to_numpy() + error, "source": "champion"})

    good = model_drift_events(ledger(1.0), features, {"temperature": 1.0})[0]
    bad = model_drift_events(ledger(3.0), features, {"temperature": 1.0})[0]
    assert good["score"] == pytest.approx(1.0, abs=0.01) and not good["drifted"]
    assert bad["score"] == pytest.approx(3.0, abs=0.01) and bad["drifted"]


# --------------------------------------------------------------- forecasting
class OneChampion:
    """Serves a real sklearn artifact for temperature only (every other metric -> persistence)."""

    def __init__(self, directory):
        self.directory = directory

    def champion(self, target):
        if target != "temperature":
            return None
        meta = json.loads((self.directory / "metadata.json").read_text())
        return self.directory, meta, {"model_registry_name": "t_forecaster", "model_registry_version": 7, "algorithm": "ridge"}


def sklearn_artifact(features, folder: Path) -> Path:
    columns = ["temperature", "humidity", "wind_speed"]
    target = features["temperature"].shift(-24)
    ok = target.notna()
    model = make_pipeline(SimpleImputer(), Ridge()).fit(features.loc[ok, columns], target[ok])
    folder.mkdir(parents=True)
    joblib.dump(model, folder / "model.joblib")
    (folder / "metadata.json").write_text(json.dumps({"artifact_type": "sklearn", "algorithm": "ridge", "feature_columns": columns}))
    return folder


def test_forecast_uses_champion_where_available_and_labels_fallbacks(tmp_path):
    features = make_features()
    engine = OneChampion(sklearn_artifact(features, tmp_path / "art"))
    result = make_forecast(features, engine, issued_at=NOW, run_id="r")

    ledger = pd.DataFrame(result.rows)
    assert set(ledger["metric"]) == set(config.METRICS)
    assert (ledger.groupby("metric").size() == 24).all()                 # 24 hours for every metric
    sources = ledger.drop_duplicates("metric").set_index("metric")["source"]
    assert sources["temperature"] == "champion" and sources["humidity"] == "persistence_fallback"
    assert ledger.loc[ledger["metric"] == "temperature", "model_version"].eq(7).all()
    assert result.wide.index.min() == features["timestamp"].iloc[-24].tz_localize(None) + pd.Timedelta(hours=24)
    assert result.wide.index.max() == features["timestamp"].iloc[-1].tz_localize(None) + pd.Timedelta(hours=24)
    assert result.wide["wind_direction"].between(0, 360).all()
    assert result.wide["humidity"].between(0, 100).all()


# ------------------------------------------------------------- full graph
def test_graph_end_to_end_with_llm(tmp_path):
    features = make_features(hot=True)
    deps, calls = make_deps(tmp_path, features)
    final = run_graph(deps)
    store = deps.store

    assert final["forecast_status"] == "ok" and not final["errors"]
    assert final["new_alert"] and {"heat_high", "heat_index_high"} <= {a["rule_id"] for a in final["alerts"]}
    assert final["report"]["headline"].startswith("Karachi braces")

    assert len(store.read(config.FORECAST_LEDGER)) > 150
    alerts = store.read(config.ALERTS)
    assert set(alerts["text_source"]) == {"llm"} and alerts["message_outdoor_workers"].str.startswith("LLM worker").all()
    reports = store.read(config.REPORTS)
    assert reports["trigger"].tolist() == ["new_alert"] and reports["text_source"].tolist() == ["llm"]
    assert set(store.read(config.AGENT_CALLS)["status"]) == {"success"}
    assert not store.read(config.DRIFT_LOG).empty
    assert store.read_state()["last_alert_signature"] == final["alert_signature"]

    # second run an hour later: same hazards -> no new alert, no LLM call, no report
    llm_calls_before = len(store.read(config.AGENT_CALLS))
    deps2, _ = make_deps(tmp_path, features, now=NOW + pd.Timedelta(hours=1))
    second = run_graph(deps2)
    assert not second["new_alert"] and second.get("report") is None
    assert len(deps2.store.read(config.AGENT_CALLS)) == llm_calls_before
    assert len(deps2.store.read(config.REPORTS)) == 1


def test_graph_survives_llm_outage_with_templates(tmp_path):
    session = FakeSession([FakeResponse(503, "down")] * 20)
    deps, _ = make_deps(tmp_path, make_features(hot=True), session=session)
    final = run_graph(deps)
    store = deps.store
    assert final["forecast_status"] == "ok"
    assert set(store.read(config.ALERTS)["text_source"]) == {"template"}
    reports = store.read(config.REPORTS)
    assert reports["text_source"].tolist() == ["template"] and len(reports["body"].iloc[0]) > 200
    failures = store.read(config.AGENT_FAILURES)
    assert (failures["kind"] == "llm_call").sum() >= 4 and set(failures["status"]) == {"server_error"}


def test_daily_report_fires_after_six_am_local_once(tmp_path):
    features = make_features()
    morning = pd.Timestamp("2026-12-24 02:30")  # 07:30 Karachi
    deps, _ = make_deps(tmp_path, features, now=morning)
    assert run_graph(deps)["report"]["generated_at"]
    assert deps.store.read(config.REPORTS)["trigger"].tolist() == ["daily"]
    deps2, _ = make_deps(tmp_path, features, now=morning + pd.Timedelta(hours=1))
    assert run_graph(deps2).get("report") is None


def test_agent_exception_is_isolated_and_logged(tmp_path):
    deps, _ = make_deps(tmp_path, make_features())
    deps.load_features = lambda: (_ for _ in ()).throw(RuntimeError("feature store unreachable"))
    final = run_graph(deps)
    assert final["forecast_status"] == "failed"
    assert {e["agent"] for e in final["errors"]} >= {"forecast_agent", "drift_agent"}
    failures = deps.store.read(config.AGENT_FAILURES)
    assert (failures["kind"] == "node_exception").sum() >= 2
    assert deps.store.read_state()["last_run_forecast_status"] == "failed"


def test_drift_triggers_one_retrain_then_respects_cooldown(tmp_path):
    drifted = make_features(shift_live=9.0)
    deps, calls = make_deps(tmp_path, drifted, force_drift=True)
    first = run_graph(deps)
    assert first["retrain_requested"] and len(calls["dispatch"]) == 1 and calls["notify"]
    log = deps.store.read(config.DRIFT_LOG)
    assert log.loc[log["drifted"] == 1, "action"].str.startswith("retraining_triggered").all()

    deps2, calls2 = make_deps(tmp_path, drifted, force_drift=True, now=NOW + pd.Timedelta(hours=7))
    second = run_graph(deps2)
    assert not second["retrain_requested"] and calls2["dispatch"] == []
    log2 = deps2.store.read(config.DRIFT_LOG)
    assert (log2["action"] == "cooldown_active_no_new_retrain").any()


def test_drift_check_is_skipped_inside_the_interval(tmp_path):
    features = make_features()
    deps, _ = make_deps(tmp_path, features, force_drift=True)
    run_graph(deps)
    deps2, _ = make_deps(tmp_path, features, now=NOW + pd.Timedelta(hours=1))
    assert run_graph(deps2)["drift_events"] == []
