"""Evaluate the 24-hour persistence baseline for every AgentWeather target."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.training.metrics import (
    circular_direction_metrics,
    regression_metrics,
)


SNAPSHOT_ROOT = Path("data/training/snapshots")
LATEST_SNAPSHOT_POINTER = Path("data/training/latest_snapshot.json")
SPLITS = ("train", "validation", "test")
SINGLE_TARGETS = (
    "aqi",
    "temperature",
    "precipitation",
    "rain_probability",
    "humidity",
    "uv_index",
    "wind_speed",
)
WIND_TARGET = "wind_direction"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def resolve_snapshot(snapshot_id: str | None = None) -> tuple[str, Path, dict]:
    """Resolve a specific snapshot or the latest snapshot pointer."""
    if snapshot_id:
        snapshot_dir = SNAPSHOT_ROOT / snapshot_id
        metadata_path = snapshot_dir / "metadata.json"
    else:
        if not LATEST_SNAPSHOT_POINTER.exists():
            raise FileNotFoundError(
                f"Could not find {LATEST_SNAPSHOT_POINTER}. "
                "Run prepare_training_data.py first."
            )

        pointer = json.loads(
            LATEST_SNAPSHOT_POINTER.read_text(encoding="utf-8")
        )
        metadata_path = Path(pointer["metadata_path"])
        if not metadata_path.is_absolute():
            metadata_path = Path.cwd() / metadata_path
        snapshot_dir = metadata_path.parent
        snapshot_id = pointer["snapshot_id"]

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Snapshot metadata was not found: {metadata_path}"
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("snapshot_id") != snapshot_id:
        raise ValueError(
            "Snapshot ID in the pointer/path does not match metadata.json."
        )

    return snapshot_id, snapshot_dir, metadata



