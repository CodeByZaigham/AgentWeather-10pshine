import os, requests
from dotenv import load_dotenv
load_dotenv()
import datetime

aqicn_api = os.getenv("AQICN_API_TOKEN")


def discover_ids() -> set[int]:
    """Stations the bounds query can find (may be only one, that's fine)."""
    try:
        r = requests.get(
            "https://api.waqi.info/v2/map/bounds/",
            params={"latlng": "24.65,66.55,25.75,67.55", "networks": "all", "token": aqicn_api},
            timeout=20,
        ).json()
        return {s["uid"] for s in r.get("data", []) if s.get("uid")} if r.get("status") == "ok" else set()
    except (requests.RequestException, ValueError):
        return set()


def fetch_station(uid: int, now: float, max_age_hours: float):
    """Returns (record, None) if fresh, (None, stale_info) otherwise."""
    try:
        resp = requests.get(f"https://api.waqi.info/feed/@{uid}/",
                            params={"token": aqicn_api}, timeout=15)
        resp.raise_for_status()
        body = resp.json()
    except (requests.RequestException, ValueError):
        return None, {"station_id": uid, "reason": "request failed"}

    if body.get("status") != "ok":
        return None, {"station_id": uid, "reason": str(body.get("data"))}

    data = body["data"]
    name = data.get("city", {}).get("name")
    ts = data.get("time", {}).get("v")
    if not ts:
        return None, {"station_id": uid, "station": name, "reason": "missing timestamp"}

    age_hours = (now - ts) / 3600
    if age_hours < 0 or age_hours > max_age_hours:
        return None, {"station_id": uid, "station": name,
                      "last_updated": data["time"].get("iso"), "age_hours": round(age_hours, 2)}

    iaqi = data.get("iaqi", {})
    return {
        "station_id": uid,
        "station": name,
        "aqi": data.get("aqi"),
        "dominant_pollutant": data.get("dominentpol"),
        "pollutants": {k: iaqi[k]["v"] for k in ("pm25", "pm10", "no2", "so2", "co", "o3")
                       if k in iaqi and "v" in iaqi[k]},
        "coordinates": data.get("city", {}).get("geo"),
        "last_updated": data["time"].get("iso"),
        "age_hours": round(age_hours, 2),
    }, None


