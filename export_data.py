import json, os
import hopsworks
from dotenv import load_dotenv

load_dotenv()

GROUPS = [("raw_aqi_observations", 1), ("raw_weather_observations", 1)]  # your names and versions

api_key = os.getenv("HOPSWORKS_API_KEY")
project_name = os.getenv("HOPSWORKS_PROJECT")

project = hopsworks.login(
    api_key_value=api_key,
    project=project_name,
)
fs = project.get_feature_store()
os.makedirs("backup", exist_ok=True)

for name, version in GROUPS:
    fg = fs.get_feature_group(name, version=version)
    df = fg.read()
    df.to_csv(f"backup/{name}.csv", index=False)
    meta = {
        "primary_key": fg.primary_key,
        "event_time": fg.event_time,
        "types": {f.name: f.type for f in fg.features},
    }
    with open(f"backup/{name}.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(name, len(df), "rows saved")