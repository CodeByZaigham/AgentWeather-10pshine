from dotenv import load_dotenv
from rich import print
import os
import requests
from urllib.parse import quote

load_dotenv()

aqicn_api = os.getenv("AQICN_API_TOKEN")


def get_AQI(city: str) -> dict:
    """Fetch real-time air quality information for a city using AQICN."""

    url = f"https://api.waqi.info/feed/{quote(city.strip())}/"

    params = {
        "token": aqicn_api
    }

    response = requests.get(url, params=params, timeout=15)
    response.raise_for_status()

    result = response.json()

    if result.get("status") != "ok":
        return {
            "error": result.get("data", "Unable to fetch AQI information")
        }

    data = result["data"]

    aqi = data.get("aqi")

    # Classify AQI
    if isinstance(aqi, (int, float)):
        if aqi <= 50:
            category = "Good"
        elif aqi <= 100:
            category = "Moderate"
        elif aqi <= 150:
            category = "Unhealthy for Sensitive Groups"
        elif aqi <= 200:
            category = "Unhealthy"
        elif aqi <= 300:
            category = "Very Unhealthy"
        else:
            category = "Hazardous"
    else:
        category = "Unavailable"

    # Extract individual pollutant values
    iaqi = data.get("iaqi", {})

    pollutants = {
        name: iaqi[name]["v"]
        for name in ["pm25", "pm10", "no2", "co", "so2", "o3"]
        if name in iaqi and "v" in iaqi[name]
    }

    return {
        "city": data.get("city", {}).get("name"),
        "aqi": aqi,
        "category": category,
        "dominant_pollutant": data.get("dominentpol"),
        "pollutants": pollutants,
        "station_coordinates": data.get("city", {}).get("geo"),
        "last_updated": data.get("time", {}).get("iso"),
        "station_url": data.get("city", {}).get("url")
    }


print(get_AQI("Karachi"))


