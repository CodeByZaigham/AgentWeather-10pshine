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


def get_target_summary(df):
     results = []

     for target in TARGET_MAPPING:
          results.append({
               "target": target,
               "available_rows": df[target].notna().sum(),
               "missing_rows": df[target].isna().sum(),
               "missing_percentage": (
                    df[target].isna().mean() * 100
               ),
          })

     return pd.DataFrame(results)


def wind_direction_degrees(wind_sin, wind_cos):
     degrees = np.degrees(
          np.arctan2(wind_sin, wind_cos)
     )

     return (degrees + 360) % 360


def main():
     from src.feature_store.hopsworks_client import get_feature_store

     fs = get_feature_store()

     fg = fs.get_feature_group(
          name="karachi_city_features",
          version=1,
     )

     df = fg.read()

     targeted = create_targets(df, horizon=24)

     summary = get_target_summary(targeted)

     print("\nTARGET AVAILABILITY")
     print(summary.to_string(index=False))

     targeted["target_wind_direction_degrees"] = (
          wind_direction_degrees(
               targeted["target_wind_sin"],
               targeted["target_wind_cos"],
          )
     )

     summary.to_csv(
          "data/eda/reports/target_availability.csv",
          index=False,
     )

     print("\nTarget engineering completed.")


if __name__ == "__main__":
     main()
