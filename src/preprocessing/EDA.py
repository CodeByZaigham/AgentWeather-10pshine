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

def plot_missing_values(df):
    missing = (
        df.isna()
        .mean()
        .mul(100)
        .sort_values(ascending=False)
    )

    missing = missing[missing > 0]

    if missing.empty:
        logger.info("No missing values found.")
        return

    plt.figure(figsize=(12, 7))

    missing.plot(kind="bar")

    plt.title("Missing Values by Feature (%)")
    plt.xlabel("Features")
    plt.ylabel("Missing Percentage")
    plt.xticks(rotation=75)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "missing_values.png",
        dpi=150,
    )

    plt.close()


def plot_distributions(df):
    for metric in METRICS:
        if metric not in df.columns:
            continue

        values = df[metric].dropna()

        if values.empty:
            continue

        plt.figure(figsize=(10, 5))

        plt.hist(
            values,
            bins=50,
            edgecolor="black",
        )

        plt.title(f"{metric} Distribution")
        plt.xlabel(metric)
        plt.ylabel("Frequency")
        plt.tight_layout()

        plt.savefig(
            PLOT_DIR / f"{metric}_distribution.png",
            dpi=150,
        )

        plt.close()


def plot_time_series(df):
    for metric in METRICS:
        if metric not in df.columns:
            continue

        data = df[["timestamp", metric]].dropna()

        if data.empty:
            continue

        plt.figure(figsize=(15, 5))

        plt.plot(
            data["timestamp"],
            data[metric],
            linewidth=0.5,
        )

        plt.title(f"{metric} Over Time")
        plt.xlabel("Timestamp")
        plt.ylabel(metric)
        plt.tight_layout()

        plt.savefig(
            PLOT_DIR / f"{metric}_time_series.png",
            dpi=150,
        )

        plt.close()


def plot_hourly_patterns(df):
    data = df.copy()

    data["local_timestamp"] = (
        data["timestamp"]
        .dt.tz_convert("Asia/Karachi")
    )

    data["local_hour"] = (
        data["local_timestamp"].dt.hour
    )

    for metric in METRICS:
        if metric not in data.columns:
            continue

        hourly = data.groupby("local_hour")[metric].mean()

        if hourly.empty:
            continue

        plt.figure(figsize=(10, 5))

        hourly.plot(marker="o")

        plt.title(f"Average {metric} by Local Hour")
        plt.xlabel("Hour of Day (Karachi)")
        plt.ylabel(metric)
        plt.xticks(range(24))
        plt.tight_layout()

        plt.savefig(
            PLOT_DIR / f"{metric}_hourly_pattern.png",
            dpi=150,
        )

        plt.close()


def plot_monthly_patterns(df):
    data = df.copy()

    data["local_timestamp"] = (
        data["timestamp"]
        .dt.tz_convert("Asia/Karachi")
    )

    data["month"] = data["local_timestamp"].dt.month

    for metric in METRICS:
        if metric not in data.columns:
            continue

        monthly = data.groupby("month")[metric].mean()

        if monthly.empty:
            continue

        plt.figure(figsize=(10, 5))

        monthly.plot(marker="o")

        plt.title(f"Average {metric} by Month")
        plt.xlabel("Month")
        plt.ylabel(metric)
        plt.xticks(range(1, 13))
        plt.tight_layout()

        plt.savefig(
            PLOT_DIR / f"{metric}_monthly_pattern.png",
            dpi=150,
        )

        plt.close()


def plot_correlation(df):
    numeric = df.select_dtypes(include="number")

    correlation = numeric.corr()

    correlation.to_csv(
        REPORT_DIR / "correlation_matrix.csv"
    )

    plt.figure(figsize=(14, 11))

    plt.imshow(
        correlation,
        aspect="auto",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
    )

    plt.colorbar(label="Correlation")

    plt.xticks(
        range(len(correlation.columns)),
        correlation.columns,
        rotation=90,
    )

    plt.yticks(
        range(len(correlation.columns)),
        correlation.columns,
    )

    plt.title("Feature Correlation Matrix")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "correlation_matrix.png",
        dpi=150,
    )

    plt.close()


def plot_aqi_coverage(df):
    if "aqi_available" not in df.columns:
        return

    coverage = (
        df.groupby(
            df["timestamp"].dt.date
        )["aqi_available"]
        .mean()
        * 100
    )

    plt.figure(figsize=(15, 5))

    coverage.plot()

    plt.title("Daily AQI Observation Coverage")
    plt.xlabel("Date")
    plt.ylabel("Hours with AQI Observations (%)")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "aqi_coverage.png",
        dpi=150,
    )

    plt.close()


def run_eda():
    logger.info("Loading processed data from Hopsworks...")

    df = load_features()

    logger.info("Starting EDA...")

    dataset_overview(df)
    descriptive_statistics(df)

    plot_missing_values(df)
    plot_distributions(df)
    plot_time_series(df)
    plot_hourly_patterns(df)
    plot_monthly_patterns(df)
    plot_correlation(df)
    plot_aqi_coverage(df)

    logger.info("EDA completed.")

    logger.info("Plots saved in: %s", PLOT_DIR)
    logger.info("Reports saved in: %s", REPORT_DIR)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_eda()

