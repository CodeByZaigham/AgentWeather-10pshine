"""SHAP and LIME explanations for every forecast target.

What is explained
-----------------
A Random Forest *explainer model* is fitted on each target's training split (the
most recent `MAX_TRAIN_ROWS` rows, a lighter forest than the production one) and
explained with

* SHAP (TreeExplainer)  - GLOBAL importance: mean |SHAP| per feature over a sample
                          of validation rows, plus LOCAL contributions for the newest
                          feature row (the one the current forecast is made from);
* LIME (tabular)        - a second, independent LOCAL explanation of the same row.

Why a surrogate instead of the champion itself: the champion may be an LSTM or
SARIMAX, which TreeExplainer cannot open, and model-agnostic SHAP on an LSTM
over 24-hour windows would be slow and hard to read. The Random Forest is trained
on exactly the same features and labels, so its attributions describe what
drives the target in this data; the dashboard says so. Wind direction is a
two-output model (sin, cos): its global importance averages both outputs and it
has no local/LIME view, because a signed contribution to "sin" is not meaningful
to a reader.

Results are written to the `karachi_explanations` table (the dashboard reads it).

    python -m src.explainability.explain_models                    # every eligible target
    python -m src.explainability.explain_models --targets temperature humidity
    python -m src.explainability.explain_models --store local
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

from src.agents import config
from src.agents.store import LedgerStore, utcnow

logger = logging.getLogger(__name__)

MAX_TRAIN_ROWS = 12_000
N_SHAP_ROWS = 600
N_BACKGROUND_ROWS = 2_000
TOP_GLOBAL = 20
TOP_LOCAL = 10


def _targets_array(target: str, frame: pd.DataFrame) -> np.ndarray:
    if target == "wind_direction":
        return frame[["target_sin", "target_cos"]].to_numpy(dtype=float)
    return pd.to_numeric(frame["target_value"], errors="coerce").to_numpy(dtype=float)


def _numeric(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    values = frame[columns].apply(pd.to_numeric, errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan)


def explain_target(
    target: str,
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    latest_row: pd.DataFrame,
    feature_columns: list[str],
    *,
    training_run_id: str = "",
    seed: int = 42,
) -> list[dict]:
    """Return explanation rows (see config.TABLES[EXPLANATIONS]) for one target."""
    import shap

    train_df = train_df.sort_values("timestamp").tail(MAX_TRAIN_ROWS)
    usable = [c for c in feature_columns if _numeric(train_df, [c])[c].notna().any()]
    imputer = SimpleImputer(strategy="median")
    X_train = pd.DataFrame(imputer.fit_transform(_numeric(train_df, usable)), columns=usable)
    y_train = _targets_array(target, train_df)

    forest = RandomForestRegressor(
        n_estimators=120, max_depth=12, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=seed
    )
    forest.fit(X_train, y_train)

    sample = validation_df.sample(min(N_SHAP_ROWS, len(validation_df)), random_state=seed)
    X_sample = pd.DataFrame(imputer.transform(_numeric(sample, usable)), columns=usable)
    X_latest = pd.DataFrame(imputer.transform(_numeric(latest_row, usable)), columns=usable)

    explainer = shap.TreeExplainer(forest)
    sample_values = np.asarray(explainer.shap_values(X_sample, check_additivity=False))
    # single output: (rows, features); two outputs: (rows, features, 2) or a list of two arrays
    global_importance = np.abs(sample_values).mean(axis=0)
    if global_importance.ndim == 2:
        global_importance = global_importance.mean(axis=1)

    now = utcnow()
    base = {"target": target, "computed_at": now, "training_run_id": training_run_id}
    rows = []
    order = np.argsort(global_importance)[::-1][:TOP_GLOBAL]
    for rank, index in enumerate(order, start=1):
        rows.append({**base, "method": "shap", "kind": "global", "feature": usable[index],
                     "value": float(global_importance[index]), "rank": rank, "n_samples": len(X_sample)})

    if target != "wind_direction":
        local_values = np.asarray(explainer.shap_values(X_latest, check_additivity=False)).reshape(-1)
        for rank, index in enumerate(np.argsort(np.abs(local_values))[::-1][:TOP_LOCAL], start=1):
            rows.append({**base, "method": "shap", "kind": "local", "feature": usable[index],
                         "value": float(local_values[index]), "rank": rank, "n_samples": 1})

        from lime.lime_tabular import LimeTabularExplainer

        background = X_train.sample(min(N_BACKGROUND_ROWS, len(X_train)), random_state=seed)
        lime_explainer = LimeTabularExplainer(
            background.to_numpy(), feature_names=usable, mode="regression", discretize_continuous=True, random_state=seed
        )
        explanation = lime_explainer.explain_instance(
            X_latest.iloc[0].to_numpy(), forest.predict, num_features=TOP_LOCAL, num_samples=1500
        )
        for rank, (index, weight) in enumerate(explanation.as_map()[1], start=1):
            rows.append({**base, "method": "lime", "kind": "local", "feature": usable[index],
                         "value": float(weight), "rank": rank, "n_samples": 1500})
    return rows


def run(targets: list[str] | None, store_name: str, run_id: str | None) -> int:
    from src.training.model_common import (
        get_target_names, get_target_splits, load_training_context, target_is_eligible,
    )

    context = load_training_context(run_id=run_id)
    latest = context.joined_data.sort_values("timestamp").tail(1)
    store = LedgerStore(store_name)
    written = 0
    for target in targets or get_target_names():
        if not target_is_eligible(context, target):
            logger.warning("Skipping %s: not eligible for model training yet.", target)
            continue
        splits = get_target_splits(context, target)
        rows = explain_target(
            target, splits["train"], splits["validation"], latest, context.feature_columns,
            training_run_id=context.run_id,
        )
        store.append(config.EXPLANATIONS, rows)
        written += len(rows)
        logger.info("%s: %s explanation rows (top feature: %s)", target, len(rows), rows[0]["feature"])
    print(store.flush())
    logger.info("Wrote %s explanation rows.", written)
    return 0


def main() -> int:
    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Compute SHAP/LIME explanations for each forecast target.")
    parser.add_argument("--targets", nargs="*")
    parser.add_argument("--store", choices=["auto", "hopsworks", "local"], default="auto")
    parser.add_argument("--run-id", default=None, help="training run to explain (default: latest)")
    args = parser.parse_args()
    return run(args.targets, args.store, args.run_id)


if __name__ == "__main__":
    raise SystemExit(main())
