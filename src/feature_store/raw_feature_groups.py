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
          online_enabled=False
     )

     feature_group.insert(
          df,
          write_options={"wait_for_job": True}
     )

     print("Weather data uploaded to Hopsworks.")

