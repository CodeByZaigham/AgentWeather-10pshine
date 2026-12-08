import pandas as pd

WEATHER_NUMERIC_COLUMNS = [
    "temperature",
    "humidity",
    "precipitation",
    "precipitation_probability",
    "uv_index",
    "wind_speed",
    "wind_sine",
    "wind_cosine",
]

def normalize_timestamp(series):
    """
    Feature Store timestamps are stored as timezone-naive UTC.
    Interpret naive timestamps as UTC.
    """
    return (
        pd.to_datetime(series, utc=True, errors="coerce")
        .dt.tz_localize(None)
    )

def clean_weather_data(df):
    df = df.copy()

    required = [
        "city",
        "timestamp",
        *WEATHER_NUMERIC_COLUMNS,
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Weather data missing columns: {sorted(missing)}"
        )

    df["timestamp"] = normalize_timestamp(df["timestamp"])

    df = df.dropna(subset=["timestamp", "city"])

    for column in WEATHER_NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    # Use one hourly record per city.
    df = df.sort_values("timestamp")
    df["timestamp"] = df["timestamp"].dt.floor("h")

    df = (
        df.drop_duplicates(
            subset=["city", "timestamp"],
            keep="last",
        )
        .sort_values("timestamp")
    )

    cleaned_groups = []

    for city, group in df.groupby("city"):
        group = group.set_index("timestamp")

        # Reindex to a complete hourly timeline.
        hourly_index = pd.date_range(
            start=group.index.min(),
            end=group.index.max(),
            freq="h",
        )

        group = group.reindex(hourly_index)
        group.index.name = "timestamp"
        group["city"] = city

        # Interpolate only short gaps for continuous variables.
        continuous_columns = [
            "temperature",
            "humidity",
            "uv_index",
            "wind_speed",
            "wind_sine",
            "wind_cosine",
        ]

        group[continuous_columns] = (
            group[continuous_columns]
            .interpolate(
                method="time",
                limit=2,
                limit_area="inside",
            )
        )

        # Do not invent precipitation or rain probability.
        # Keep missing values for downstream model imputation.
        group["wind_sine"] = group["wind_sine"].clip(-1, 1)
        group["wind_cosine"] = group["wind_cosine"].clip(-1, 1)

        # Re-normalize the interpolated circular direction.
        magnitude = (
            group["wind_sine"] ** 2
            + group["wind_cosine"] ** 2
        ) ** 0.5

        valid = magnitude.notna() & (magnitude > 0)

        group.loc[valid, "wind_sine"] = (
            group.loc[valid, "wind_sine"] / magnitude[valid]
        )

        group.loc[valid, "wind_cosine"] = (
            group.loc[valid, "wind_cosine"] / magnitude[valid]
        )

        cleaned_groups.append(group.reset_index())

    if not cleaned_groups:
        return pd.DataFrame()

    result = pd.concat(cleaned_groups, ignore_index=True)

    return result.sort_values(["city", "timestamp"]).reset_index(drop=True)
