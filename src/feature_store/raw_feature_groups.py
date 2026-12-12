import json
import pandas as pd
from src.feature_store.hopsworks_client import get_feature_store


def utc_timestamp(value, local_timezone=None):

     timestamp = pd.Timestamp(value)

     if timestamp.tzinfo is None:
          if local_timezone:
               timestamp = timestamp.tz_localize(local_timezone)
          else:
               timestamp = timestamp.tz_localize("UTC")

     return timestamp.tz_convert("UTC").tz_localize(None)


def upload_weather(weather):

     fs = get_feature_store()

     timestamp = utc_timestamp(
          weather["time"],
          local_timezone="Asia/Karachi"
     )

     ingestion_time = pd.Timestamp.now(
          tz="UTC"
     ).tz_localize(None)

     df = pd.DataFrame([{
          "city": weather["city"],
          "timestamp": timestamp,
          "ingestion_timestamp": ingestion_time,
          "temperature": weather["temperature"],
          "humidity": weather["humidity"],
          "precipitation": weather["precipitation"],
          "precipitation_probability": weather["precipitation_probability"],
          "uv_index": weather["uv_index"],
          "wind_speed": weather["wind_speed"],
          "wind_sine": weather["wind_sine"],
          "wind_cosine": weather["wind_cosine"],
          "raw_payload_json": json.dumps(weather)
     }])

     feature_group = fs.get_or_create_feature_group(
          name="raw_weather_observations",
          version=1,
          description="Raw hourly weather observations for Karachi",
          primary_key=["city", "timestamp"],
          event_time="timestamp",
          online_enabled=False,
          time_travel_format="DELTA",
          stream=False,
          statistics_config=False
     )

     feature_group.insert(
          df,
          write_options={"wait_for_job": True}
     )

     print("Weather data uploaded to Hopsworks.")


def upload_aqi(stations):

     if not stations:
          print("No AQI observations received.")
          return

     fs = get_feature_store()

     ingestion_time = pd.Timestamp.now(
          tz="UTC"
     ).tz_localize(None)

     records = []

     for station in stations:

          lat, lon = station["coordinates"]

          records.append({
               "station_id": int(station["station_id"]),
               "timestamp": utc_timestamp(
                    station["last_updated"]
               ),
               "ingestion_timestamp": ingestion_time,
               "city": "Karachi",
               "station": station["station"].strip(),
               "aqi": station["aqi"],
               "dominant_pollutant": station["dominant_pollutant"],
               "pm25": station["pollutants"].get("pm25"),
               "pm10": station["pollutants"].get("pm10"),
               "latitude": lat,
               "longitude": lon,
               "raw_payload_json": json.dumps(station)
          })

     df = pd.DataFrame(records)

     feature_group = fs.get_or_create_feature_group(
          name="raw_aqi_observations",
          version=1,
          description="Raw AQICN monitoring station observations for Karachi",
          primary_key=["station_id", "timestamp"],
          event_time="timestamp",
          online_enabled=False,
          time_travel_format="DELTA",
          stream=False,
          statistics_config=False
     )

     # "-" represents missing or unavailable sensor data. PyArrow cannot convert '-' into an integer,
     # This converts:
     #      - "-" → <NA>
     #      - "182" → 182
     #      - "75" → 75
     df = df.replace("-", None)

     numeric_columns = [
          "aqi",
          "pm25",
          "pm10",
     ]

     for col in numeric_columns:
          if col in df.columns:
               df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

     feature_group.insert(
          df,
          write_options={"wait_for_job": True}
     )

     print(f"Uploaded {len(df)} AQI observations to Hopsworks.")
