"""Forecast Ledger and monitoring store for the agent layer.

One small class, `LedgerStore`, is the only thing the agents use to persist
anything: forecasts, LLM call logs, failures, alerts, reports, drift events and
the key/value state that the agents share between runs.

Two interchangeable backends:

* ``hopsworks``  - production. Each table is a Delta Feature Group, written with
  an upsert. Rows are buffered in memory and written ONCE per table in
  ``flush()``, because every Hopsworks insert costs several seconds.
* ``local``      - JSON-lines files under ``data/logs_local``. Used for local
  development and the unit tests, and it needs no network.

Resilience (your README documents a HopsFS write outage): if a Hopsworks write
fails, the rows are NOT lost and the agent run does not crash. They are spilled
to ``data/logs_fallback/<table>/*.jsonl`` and replayed at the start of the next
run. In GitHub Actions the workflow uploads that folder as an artifact so the
rows survive even when the runner is discarded.
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from pathlib import Path

import pandas as pd

from src.agents import config

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
LOCAL_ROOT = ROOT / "data" / "logs_local"
FALLBACK_ROOT = ROOT / "data" / "logs_fallback"


def utcnow() -> pd.Timestamp:
    """Current time as a timezone-naive UTC timestamp (project convention)."""
    return pd.Timestamp.now(tz="UTC").tz_localize(None).floor("us")


def new_id(prefix: str = "") -> str:
    return f"{prefix}{uuid.uuid4().hex[:16]}"


def coerce(table: str, data) -> pd.DataFrame:
    """Return `data` as a DataFrame with exactly the table's columns and dtypes."""
    schema = config.TABLES[table]["schema"]
    frame = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(list(data))
    for column in schema:
        if column not in frame.columns:
            frame[column] = None
    frame = frame[list(schema)].copy()

    for column, kind in schema.items():
        if kind == "ts":
            values = pd.to_datetime(frame[column], utc=True, errors="coerce")
            frame[column] = values.dt.tz_localize(None).astype("datetime64[us]")
        elif kind == "int":
            frame[column] = (
                pd.to_numeric(frame[column], errors="coerce").fillna(0).astype("int64")
            )
        elif kind == "float":
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
        else:
            frame[column] = frame[column].where(frame[column].notna(), "").astype(str)
    return frame.reset_index(drop=True)


class _LocalBackend:
    name = "local"

    def __init__(self, root: Path = LOCAL_ROOT):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, table: str) -> Path:
        return self.root / f"{table}.jsonl"

    def insert(self, table: str, frame: pd.DataFrame) -> None:
        payload = frame.to_json(orient="records", lines=True, date_format="iso").rstrip("\n")
        with self._path(table).open("a", encoding="utf-8") as handle:
            handle.write(payload + "\n")

    def read(self, table: str, since: pd.Timestamp | None) -> pd.DataFrame:
        path = self._path(table)
        if not path.exists() or path.stat().st_size == 0:
            return coerce(table, [])
        frame = pd.read_json(path, lines=True, convert_dates=False, dtype=False)
        frame = coerce(table, frame)
        # mimic the Feature Group upsert: the last write for a primary key wins
        frame = frame.drop_duplicates(config.TABLES[table]["primary_key"], keep="last")
        return _filter_since(table, frame, since)


class _HopsworksBackend:
    name = "hopsworks"

    def __init__(self):
        from src.training.training_store import get_feature_store

        self.fs = get_feature_store()
        self._groups: dict[str, object] = {}

    def _group(self, table: str, create: bool):
        if table in self._groups:
            return self._groups[table]
        spec = config.TABLES[table]
        group = None
        if create:
            from src.training.training_store import get_or_create_delta_feature_group

            group = get_or_create_delta_feature_group(
                self.fs,
                name=table,
                version=config.TABLE_VERSION,
                description=spec["description"],
                primary_key=spec["primary_key"],
                event_time=spec["event_time"],
            )
        else:
            try:
                group = self.fs.get_feature_group(name=table, version=config.TABLE_VERSION)
            except Exception:  # not created yet
                group = None
        if group is not None:
            self._groups[table] = group
        return group

    def insert(self, table: str, frame: pd.DataFrame) -> None:
        self._group(table, create=True).insert(
            frame,
            overwrite=False,
            operation="upsert",
            write_options={"wait_for_job": True},
        )

    def read(self, table: str, since: pd.Timestamp | None) -> pd.DataFrame:
        group = self._group(table, create=False)
        if group is None:
            return coerce(table, [])
        frame = None
        event_time = config.TABLES[table]["event_time"]
        if since is not None:
            try:  # push the time filter down to the query engine when it is supported
                frame = group.select_all().filter(group.get_feature(event_time) >= since).read()
            except Exception as exc:
                logger.info("Filtered read of %s unsupported (%s); reading all rows.", table, exc)
        if frame is None:
            frame = group.read()
        if frame is None or frame.empty:
            return coerce(table, [])
        return _filter_since(table, coerce(table, frame), since)


def _filter_since(table: str, frame: pd.DataFrame, since) -> pd.DataFrame:
    if since is None or frame.empty:
        return frame
    column = config.TABLES[table]["event_time"]
    cutoff = pd.Timestamp(since).tz_localize(None) if pd.Timestamp(since).tzinfo else pd.Timestamp(since)
    return frame.loc[frame[column] >= cutoff].reset_index(drop=True)


class LedgerStore:
    """Buffered writer/reader for every agent-layer table."""

    def __init__(self, backend: str = "auto", fallback_root: Path = FALLBACK_ROOT, local_root: Path = LOCAL_ROOT):
        if backend == "auto":
            backend = "hopsworks" if os.getenv("HOPSWORKS_API_KEY") else "local"
        self.backend_name = backend
        self._local_root = local_root
        self._backend = None
        self.fallback_root = Path(fallback_root)
        self._buffer: dict[str, list[dict]] = {}
        self.last_flush: dict[str, str] = {}

    @property
    def backend(self):
        if self._backend is None:
            self._backend = _LocalBackend(self._local_root) if self.backend_name == "local" else _HopsworksBackend()
        return self._backend

    # ------------------------------------------------------------------ write
    def append(self, table: str, rows: list[dict] | dict) -> None:
        if table not in config.TABLES:
            raise KeyError(f"Unknown ledger table: {table}")
        if isinstance(rows, dict):
            rows = [rows]
        self._buffer.setdefault(table, []).extend(rows)

    def log_failure(self, *, agent: str, kind: str, status: str, error: str, fallback: str = "", run_id: str = "") -> None:
        self.append(
            config.AGENT_FAILURES,
            {
                "failure_id": new_id("f_"),
                "timestamp": utcnow(),
                "agent": agent,
                "kind": kind,
                "status": status,
                "error_message": str(error)[:2000],
                "fallback_used": fallback,
                "run_id": run_id,
            },
        )

    def flush(self) -> dict[str, str]:
        """Write every buffered table once. Never raises; failed tables are spilled to disk."""
        outcome: dict[str, str] = {}
        for table, rows in list(self._buffer.items()):
            if not rows:
                continue
            frame = coerce(table, rows)
            try:
                self.backend.insert(table, frame)
                outcome[table] = f"ok ({len(frame)} rows)"
            except Exception as exc:
                self._spill(table, frame)
                outcome[table] = f"spilled to disk: {type(exc).__name__}: {str(exc)[:200]}"
                logger.error("Could not write %s to %s: %s", table, self.backend_name, exc)
            self._buffer[table] = []
        self.last_flush = outcome
        return outcome

    def _spill(self, table: str, frame: pd.DataFrame) -> None:
        folder = self.fallback_root / table
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{utcnow().strftime('%Y%m%dT%H%M%S%f')}.jsonl"
        payload = frame.to_json(orient="records", lines=True, date_format="iso").rstrip("\n")
        path.write_text(payload + "\n", encoding="utf-8")

    def replay_fallback(self) -> int:
        """Retry rows that an earlier run could not write. Returns rows replayed."""
        replayed = 0
        if not self.fallback_root.exists():
            return 0
        for path in sorted(self.fallback_root.glob("*/*.jsonl")):
            table = path.parent.name
            if table not in config.TABLES:
                continue
            try:
                frame = coerce(table, pd.read_json(path, lines=True, convert_dates=False, dtype=False))
                self.backend.insert(table, frame)
                path.unlink()
                replayed += len(frame)
            except Exception as exc:
                logger.warning("Replay of %s failed, keeping the file: %s", path.name, exc)
                break  # the store is still unreachable; do not hammer it
        if replayed:
            logger.info("Replayed %s previously spilled rows.", replayed)
        return replayed

    # ------------------------------------------------------------------- read
    def read(self, table: str, since: pd.Timestamp | None = None) -> pd.DataFrame:
        return self.backend.read(table, since)

    def read_state(self) -> dict:
        frame = self.read(config.AGENT_STATE)
        state: dict = {}
        if frame.empty:
            return state
        for row in frame.sort_values("updated_at").itertuples(index=False):
            try:
                state[row.key] = json.loads(row.value_json)
            except (TypeError, ValueError):
                continue
        return state

    def write_state(self, updates: dict) -> None:
        now = utcnow()
        self.append(
            config.AGENT_STATE,
            [
                {"key": key, "value_json": json.dumps(value, default=str), "updated_at": now}
                for key, value in updates.items()
            ],
        )
