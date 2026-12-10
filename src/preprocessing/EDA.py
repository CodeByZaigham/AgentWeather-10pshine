import logging
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from src.feature_store.hopsworks_client import get_feature_store


logger = logging.getLogger(__name__)

PLOT_DIR = Path("data/eda/plots")
REPORT_DIR = Path("data/eda/reports")

METRICS = [
    "temperature",
    "precipitation",
    "precipitation_probability",
    "humidity",
    "uv_index",
    "wind_speed",
    "wind_direction",
    "aqi_mean",
]

PLOT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def load_features():
     fs = get_feature_store()

     fg = fs.get_feature_group(
          name="karachi_city_features",
          version=1,
     )

     df = fg.read()

     if df.empty:
          raise ValueError("Processed Feature Group is empty.")

     df["timestamp"] = pd.to_datetime(
          df["timestamp"],
          utc=True,
     )

     df["wind_direction"] = (
          np.degrees(
               np.arctan2(df["wind_sine"], df["wind_cosine"])
          ) + 360
     ) % 360

     return df.sort_values("timestamp").reset_index(drop=True)


def dataset_overview(df):
    logger.info("Dataset shape: %s", df.shape)

    logger.info(
        "Date range: %s to %s",
        df["timestamp"].min(),
        df["timestamp"].max(),
    )

    logger.info(
        "Duplicate city/timestamp rows: %s",
        df.duplicated(["city", "timestamp"]).sum(),
    )

    overview = pd.DataFrame({
        "column": df.columns,
        "data_type": df.dtypes.astype(str).values,
        "missing_count": df.isna().sum().values,
        "missing_percentage": (
            df.isna().mean().values * 100
        ).round(2),
        "unique_values": df.nunique().values,
    })

    overview.to_csv(
        REPORT_DIR / "dataset_overview.csv",
        index=False,
    )

    print("\nDATASET OVERVIEW")
    print(overview.to_string(index=False))


def descriptive_statistics(df):
    available_metrics = [
        column for column in METRICS
        if column in df.columns
    ]

    statistics = df[available_metrics].describe().T

    statistics["missing_count"] = (
        df[available_metrics].isna().sum()
    )

    statistics["missing_percentage"] = (
        df[available_metrics].isna().mean() * 100
    ).round(2)

    statistics.to_csv(
        REPORT_DIR / "descriptive_statistics.csv"
    )

    print("\nDESCRIPTIVE STATISTICS")
    print(statistics)


