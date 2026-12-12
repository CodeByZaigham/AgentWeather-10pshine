import json, os
from pathlib import Path
import hopsworks
import pandas as pd

api_key = os.getenv("HOPSWORKS_API_KEY")
project_name = os.getenv("HOPSWORKS_PROJECT")

project = hopsworks.login(
    api_key_value=api_key,
    project=project_name,
)
fs = project.get_feature_store()

NUMBERS = {"int": "Int32", "bigint": "Int64", "float": "float32", "double": "float64"}

for meta_file in Path("backup").glob("*.json"):
    name = meta_file.stem
    meta = json.loads(meta_file.read_text())
    df = pd.read_csv(meta_file.with_suffix(".csv"))

    for col, kind in meta["types"].items():
        if kind == "timestamp":
            df[col] = pd.to_datetime(df[col], utc=True, format="ISO8601")
        elif kind == "date":
            df[col] = pd.to_datetime(df[col]).dt.date
        elif kind in NUMBERS:
            df[col] = df[col].astype(NUMBERS[kind])

    fg = fs.get_or_create_feature_group(
        name=name,
        version=1,
        primary_key=meta["primary_key"],
        event_time=meta["event_time"],
        online_enabled=False,
        time_travel_format="DELTA",
        stream=False,
        statistics_config=False,
    )
    fg.insert(df)
    print(name, len(df), "rows uploaded")