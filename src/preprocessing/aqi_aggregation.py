
import pandas as pd


def aggregate_aqi_by_hour(df):
    if df.empty:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "aqi_mean",
                "aqi_median",
                "aqi_max",
                "aqi_min",
                "aqi_std",
                "station_count",
                "pm25_mean",
                "pm25_max",
                "pm10_mean",
                "pm10_max",
            ]
        )

    df = df.copy()

    aggregations = {
        "aqi": [
            "mean",
            "median",
            "max",
            "min",
            "std",
        ],
        "station_id": "nunique",
        "pm25": ["mean", "max"],
        "pm10": ["mean", "max"],
    }

    hourly = (
        df.groupby("timestamp")
        .agg(aggregations)
    )

    hourly.columns = [
        "aqi_mean",
        "aqi_median",
        "aqi_max",
        "aqi_min",
        "aqi_std",
        "station_count",
        "pm25_mean",
        "pm25_max",
        "pm10_mean",
        "pm10_max",
    ]

    hourly = hourly.reset_index()

    hourly["station_count"] = (
        hourly["station_count"].fillna(0).astype("int64")
    )

    return hourly.sort_values("timestamp").reset_index(drop=True)
