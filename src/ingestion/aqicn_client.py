from dotenv import load_dotenv
from rich import print
from datetime import datetime, timezone
import os
import requests

load_dotenv()

aqicn_api = os.getenv("AQICN_API_TOKEN")


def get_AQI(city: str = "Karachi", max_age_hours: int = 6) -> dict:
    """Fetch current AQI data from all available stations in Karachi."""

    # Karachi geographical boundaries
    bounds = "25.75,66.55,24.65,67.55"

    # Step 1: Get all stations within geographical boundaries
    url = "https://api.waqi.info/v2/map/bounds/"

    params = {
        "latlng": bounds,
        "token": aqicn_api
    }

    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()

    result = response.json()

    if result.get("status") != "ok":
        return {"error": result.get("data")}

    stations = result.get("data", [])

    current_time = datetime.now(timezone.utc).timestamp()

    current_stations = []
    stale_stations = []

    # Step 2: Fetch detailed data for every station
    for station in stations:

        uid = station.get("uid")

        if not uid:
            continue

        station_url = f"https://api.waqi.info/feed/@{uid}/"

        station_response = requests.get(
            station_url,
            params={"token": aqicn_api},
            timeout=15
        )

        station_response.raise_for_status()

        station_result = station_response.json()

        if station_result.get("status") != "ok":
            continue

        data = station_result["data"]

        # Step 3: Check station's last update timestamp
        timestamp = data.get("time", {}).get("v")

        if not timestamp:
            stale_stations.append({
                "station": station.get("station", {}).get("name"),
                "reason": "Missing update timestamp"
            })
            continue

        age_hours = (current_time - timestamp) / 3600

        if age_hours < 0 or age_hours > max_age_hours:
            stale_stations.append({
                "station": data.get("city", {}).get("name"),
                "last_updated": data.get("time", {}).get("iso"),
                "age_hours": round(age_hours, 2)
            })
            continue

        # Step 4: Extract pollutant information
        iaqi = data.get("iaqi", {})

        pollutants = {
            name: iaqi[name]["v"]
            for name in ["pm25", "pm10", "no2", "so2", "co", "o3"]
            if name in iaqi and "v" in iaqi[name]
        }

        current_stations.append({
            "station_id": uid,
            "station": data.get("city", {}).get("name"),
            "aqi": data.get("aqi"),
            "dominant_pollutant": data.get("dominentpol"),
            "pollutants": pollutants,
            "coordinates": data.get("city", {}).get("geo"),
            "last_updated": data.get("time", {}).get("iso"),
            "age_hours": round(age_hours, 2)
        })

    # Step 5: Return current station information
    return {
        "city": city,
        "total_stations_discovered": len(stations),
        "current_stations_count": len(current_stations),
        "stale_stations_count": len(stale_stations),
        "stations": current_stations,
        "stale_stations": stale_stations
    }


print(get_AQI("Karachi"))
