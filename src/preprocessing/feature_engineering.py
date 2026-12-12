
import numpy as np
import pandas as pd


LOCAL_TIMEZONE = "Asia/Karachi"


def add_time_features(df):
    df = df.copy()

    # Keep the original timestamp in UTC.
    timestamp = pd.to_datetime(
        df["timestamp"],
        utc=True,
    )

    # Calendar features use Karachi local time.
    local_timestamp = timestamp.dt.tz_convert(
        LOCAL_TIMEZONE
    )

    df["hour"] = local_timestamp.dt.hour
    df["day"] = local_timestamp.dt.day
    df["day_of_week"] = local_timestamp.dt.dayofweek
    df["month"] = local_timestamp.dt.month

    df["is_weekend"] = (
        local_timestamp.dt.dayofweek >= 5
    ).astype("int8")

    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    df["month_sin"] = np.sin(
        2 * np.pi * (df["month"] - 1) / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * (df["month"] - 1) / 12
    )

    return df


def add_derived_features(df):
    df = df.copy()

    df = df.sort_values(
        ["city", "timestamp"]
        if "city" in df.columns
        else ["timestamp"]
    ).reset_index(drop=True)

    columns = [
        "temperature",
        "humidity",
        "precipitation",
        "wind_speed",
        "aqi_mean",
        "pm25_mean",
        "pm10_mean",
    ]

    if "city" in df.columns:
        groups = df.groupby("city", sort=False)
    else:
        groups = None

    for column in columns:
        if column not in df.columns:
            continue

        if groups is not None:
            df[f"{column}_change_1h"] = (
                groups[column].diff()
            )
        else:
            df[f"{column}_change_1h"] = (
                df[column].diff()
            )

        for window in [3, 6, 24]:

            if groups is not None:
                rolling = groups[column].transform(
                    lambda series: series.rolling(
                        window=window,
                        min_periods=1,
                    ).mean()
                )
            else:
                rolling = df[column].rolling(
                    window=window,
                    min_periods=1,
                ).mean()

            df[f"{column}_rolling_{window}h"] = rolling

    return df


def build_features(weather_df, aqi_df):

    weather_df = weather_df.copy()
    aqi_df = aqi_df.copy()

    if weather_df.empty:
        raise ValueError(
            "No weather records available."
        )

    if weather_df["timestamp"].duplicated().any():
        raise ValueError(
            "Duplicate weather timestamps detected."
        )

    if aqi_df["timestamp"].duplicated().any():
        raise ValueError(
            "Duplicate aggregated AQI timestamps detected."
        )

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
        features["station_count"]
        .fillna(0)
        .astype("int64")
    )

    features = add_time_features(features)

    features = add_derived_features(features)

    return features.sort_values(
        "timestamp"
    ).reset_index(drop=True)
