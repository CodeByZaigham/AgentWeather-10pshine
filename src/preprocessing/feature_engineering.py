import numpy as np
import pandas as pd


def add_time_features(df):
    df = df.copy()

    timestamp = df["timestamp"]

    df["hour"] = timestamp.dt.hour
    df["day"] = timestamp.dt.day
    df["day_of_week"] = timestamp.dt.dayofweek
    df["month"] = timestamp.dt.month
    df["is_weekend"] = (
        timestamp.dt.dayofweek >= 5
    ).astype("int8")

    # Cyclical hour encoding.
    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )
    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    # Cyclical month encoding.
    df["month_sin"] = np.sin(
        2 * np.pi * (df["month"] - 1) / 12
    )
    df["month_cos"] = np.cos(
        2 * np.pi * (df["month"] - 1) / 12
    )

    return df


def add_derived_features(df):
    df = df.copy()

    df = df.sort_values("timestamp")

    columns = [
        "temperature",
        "humidity",
        "precipitation",
        "wind_speed",
        "aqi_mean",
        "pm25_mean",
        "pm10_mean",
    ]

    for column in columns:
        if column not in df.columns:
            continue

        # Change compared with previous hour.
        df[f"{column}_change_1h"] = df[column].diff()

        # Rolling means include the current and previous observations.
        for window in [3, 6, 24]:
            df[f"{column}_rolling_{window}h"] = (
                df[column]
                .rolling(
                    window=window,
                    min_periods=1,
                )
                .mean()
            )

    return df


def build_features(weather_df, aqi_df):
    # Weather provides the complete hourly timeline.
    weather_df = weather_df.copy()
    aqi_df = aqi_df.copy()

    if weather_df.empty:
        raise ValueError("No weather records available.")

    features = weather_df.merge(
        aqi_df,
        on="timestamp",
        how="left",
        validate="one_to_one",
    )

    features["city"] = "Karachi"

    features["aqi_available"] = (
        features["station_count"].notna()
    ).astype("int8")

    features["station_count"] = (
        features["station_count"].fillna(0).astype("int64")
    )

    features = add_time_features(features)
    features = add_derived_features(features)

    return features.sort_values(
        "timestamp"
    ).reset_index(drop=True)
