import pandas as pd
from src.feature_store.hopsworks_client import get_feature_store

def main():
     fs = get_feature_store()

     fg = fs.get_feature_group(
          name="karachi_city_features",
          version=1
     )

     df = fg.read()

     df["timestamp"] = pd.to_datetime(
          df["timestamp"],
          utc=True
     )

     df = df.sort_values("timestamp").reset_index(drop=True)

     print("\n========== DATASET CHECK ==========")

     print("Total rows:", len(df))
     print("Duplicate timestamps:", df["timestamp"].duplicated().sum())

     print("\n========== AQI OBSERVATIONS ==========")

     aqi = df[df["aqi_available"] == 1].copy()

     print("AQI records:", len(aqi))

     print("\nAQI observation dates:")
     print(
          aqi[
               [
                    "timestamp",
                    "aqi_mean",
                    "aqi_max",
                    "pm25_mean",
                    "pm10_mean",
                    "station_count"
               ]
          ].to_string(index=False)
     )

     print("\n========== AQI DATE DISTRIBUTION ==========")

     if not aqi.empty:
          print("First AQI observation:", aqi["timestamp"].min())
          print("Last AQI observation:", aqi["timestamp"].max())

          print("\nAQI observations per day:")
          print(
               aqi.groupby(
                    aqi["timestamp"].dt.date
               ).size()
          )

     print("\n========== RAIN PROBABILITY ==========")

     print(
          "Available:",
          df["precipitation_probability"].notna().sum()
     )

     print(
          "Missing:",
          df["precipitation_probability"].isna().sum()
     )

     print("\nMissing probability by year:")
     print(
          df.groupby(
               df["timestamp"].dt.year
          )["precipitation_probability"]
          .agg(["count", "size"])
     )

     print("\n========== STATION COUNT ==========")

     print(df["station_count"].value_counts().sort_index())


if __name__ == "__main__":
     main()
