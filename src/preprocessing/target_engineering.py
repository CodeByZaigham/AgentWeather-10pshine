import numpy as np
import pandas as pd


TARGET_MAPPING = {
     "target_aqi": "aqi_mean",
     "target_temperature": "temperature",
     "target_precipitation": "precipitation",
     "target_rain_probability": "precipitation_probability",
     "target_humidity": "humidity",
     "target_uv_index": "uv_index",
     "target_wind_speed": "wind_speed",
     "target_wind_sin": "wind_sine",
     "target_wind_cos": "wind_cosine",
}


def create_targets(df, horizon=24):
     df = df.copy()

     df["timestamp"] = pd.to_datetime(
          df["timestamp"],
          utc=True,
     )

     df = df.sort_values("timestamp").reset_index(drop=True)

     if df["timestamp"].duplicated().any():
          raise ValueError("Duplicate timestamps detected.")

     # Verify the dataset has a continuous hourly timeline.
     gaps = df["timestamp"].diff().dropna()

     if not gaps.eq(pd.Timedelta(hours=1)).all():
          raise ValueError(
               "Hourly timeline contains missing or irregular timestamps. "
               "Fix the timeline before creating targets."
          )

     df["target_timestamp"] = (
          df["timestamp"] + pd.Timedelta(hours=horizon)
     )

     for target_name, source_column in TARGET_MAPPING.items():
          if source_column not in df.columns:
               raise ValueError(
                    f"Missing target source column: {source_column}"
               )

          df[target_name] = df[source_column].shift(-horizon)

     return df


