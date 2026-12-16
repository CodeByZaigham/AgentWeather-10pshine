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


def _read_split(snapshot_dir: Path, target_name: str, split_name: str) -> pd.DataFrame:
    path = snapshot_dir / "datasets" / target_name / f"{split_name}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing prepared dataset: {path}. Re-run prepare_training_data.py."
        )
    return pd.read_parquet(path)


def _evaluate_single_target(
    snapshot_dir: Path,
    target_name: str,
    split_name: str,
) -> dict:
    dataset = _read_split(snapshot_dir, target_name, split_name)

    required = {"target_value", "baseline_value"}
    missing = required - set(dataset.columns)
    if missing:
        raise ValueError(
            f"{target_name}/{split_name} is missing columns: {sorted(missing)}"
        )

    metrics = regression_metrics(
        dataset["target_value"],
        dataset["baseline_value"],
    )

    return {
        "target": target_name,
        "split": split_name,
        "baseline": "24_hour_persistence",
        **metrics,
    }


def _evaluate_wind_direction(
    snapshot_dir: Path,
    split_name: str,
) -> dict:
    dataset = _read_split(snapshot_dir, WIND_TARGET, split_name)

    required = {
        "target_sin",
        "target_cos",
        "baseline_sin",
        "baseline_cos",
    }
    missing = required - set(dataset.columns)
    if missing:
        raise ValueError(
            f"{WIND_TARGET}/{split_name} is missing columns: {sorted(missing)}"
        )

    metrics = circular_direction_metrics(
        true_sin=dataset["target_sin"],
        true_cos=dataset["target_cos"],
        predicted_sin=dataset["baseline_sin"],
        predicted_cos=dataset["baseline_cos"],
    )

    return {
        "target": WIND_TARGET,
        "split": split_name,
        "baseline": "24_hour_persistence",
        **metrics,
    }


def run_baseline_evaluation(
    snapshot_id: str | None = None,
) -> tuple[Path, pd.DataFrame]:
    """Evaluate persistence on train, validation and test for each target."""
    snapshot_id, snapshot_dir, metadata = resolve_snapshot(snapshot_id)
    logger.info("Evaluating persistence baseline for snapshot %s", snapshot_id)

    target_metadata = metadata.get("targets", {})
    records = []

    for target_name in SINGLE_TARGETS:
        if target_name not in target_metadata:
            logger.warning("Target %s is absent from snapshot metadata; skipping.", target_name)
            continue

        for split_name in SPLITS:
            record = _evaluate_single_target(
                snapshot_dir,
                target_name,
                split_name,
            )
            record["eligible_for_model_training"] = bool(
                target_metadata[target_name].get("eligible_for_model_training", False)
            )
            records.append(record)

    if WIND_TARGET in target_metadata:
        for split_name in SPLITS:
            record = _evaluate_wind_direction(
                snapshot_dir,
                split_name,
            )
            record["eligible_for_model_training"] = bool(
                target_metadata[WIND_TARGET].get("eligible_for_model_training", False)
            )
            records.append(record)

    results = pd.DataFrame(records)
    if results.empty:
        raise ValueError("No target datasets were found in the selected snapshot.")

    output_dir = snapshot_dir / "baseline"
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "baseline_metrics.csv"
    json_path = output_dir / "baseline_metrics.json"

    results.to_csv(csv_path, index=False)

    report = {
        "snapshot_id": snapshot_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline": "24_hour_persistence",
        "definition": "Predict the value observed at feature timestamp t as the target at t+24 hours.",
        "metrics": records,
        "evaluation_note": (
            "Use validation metrics for model selection. Keep test metrics as a final "
            "holdout comparison after model choices are fixed. Wind direction is "
            "evaluated with circular angular errors in degrees; sine and cosine "
            "component metrics are also reported."
        ),
    }
    json_path.write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    logger.info("Baseline report saved to %s", output_dir)

    display_columns = [
        column
        for column in (
            "target",
            "split",
            "n_samples",
            "rmse",
            "mae",
            "r2",
            "circular_mae_degrees",
            "circular_rmse_degrees",
            "eligible_for_model_training",
        )
        if column in results.columns
    ]
    logger.info("\n%s", results[display_columns].to_string(index=False))

    return output_dir, results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the 24-hour persistence baseline."
    )
    parser.add_argument(
        "--snapshot-id",
        default=None,
        help="Evaluate a specific prepared snapshot (defaults to latest).",
    )
    args = parser.parse_args()
    run_baseline_evaluation(snapshot_id=args.snapshot_id)


if __name__ == "__main__":
    main()
