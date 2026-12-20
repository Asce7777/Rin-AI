"""Weather: current conditions and a three-day outlook, no API key.

A place name is sent to Open-Meteo's geocoder and its coordinates to a
forecast service (Open-Meteo, then wttr.in if that does not answer). The
user's home location is remembered in ``.rin/assistant.json`` (or
``RIN_HOME_LOCATION``) so "what's the weather" and the daily briefing need no
location each time.
"""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, Optional

import requests

from tools.registry import ToolContext, ToolDefinition, ToolRegistry, ToolSchema

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WTTR_URL = "https://wttr.in/{latitude},{longitude}"
PROVIDER_RETRY_SECONDS = 600.0
_HEADERS = {"User-Agent": "RinAssistant/1.0"}

# WMO weather interpretation codes, as Open-Meteo reports them.
_WMO = {
    0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast",
    45: "foggy", 48: "freezing fog",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    56: "light freezing drizzle", 57: "freezing drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain",
    66: "light freezing rain", 67: "freezing rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains",
    80: "light showers", 81: "showers", 82: "violent showers",
    85: "light snow showers", 86: "snow showers",
    95: "thunderstorms", 96: "thunderstorms with hail", 99: "severe thunderstorms with hail",
}


def describe_code(code: Any) -> str:
    try:
        return _WMO.get(int(code), "unsettled")
    except (TypeError, ValueError):
        return "unknown"


def _state_path(root: Optional[Path] = None) -> Path:
    base = Path(root) if root is not None else Path(__file__).resolve().parent.parent
    return base / ".rin" / "assistant.json"


def _read_state(root: Optional[Path] = None) -> Dict[str, Any]:
    try:
        data = json.loads(_state_path(root).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def home_location(root: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """The saved home place ({name, latitude, longitude}) or just a configured name."""
    saved = _read_state(root).get("home_location")
    if isinstance(saved, dict) and saved.get("name"):
        return saved
    configured = os.environ.get("RIN_HOME_LOCATION", "").strip()
    return {"name": configured} if configured else None


def save_home_location(place: Dict[str, Any], root: Optional[Path] = None) -> None:
    path = _state_path(root)
    state = _read_state(root)
    state["home_location"] = {key: place[key] for key in ("name", "latitude", "longitude") if key in place}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _units() -> str:
    return "metric" if os.environ.get("RIN_WEATHER_UNITS", "imperial").strip().lower() == "metric" else "imperial"


def geocode(name: str, *, timeout: float = 8.0) -> Dict[str, Any]:
    """Resolve a place name. "Paris, Texas" narrows by the part after the comma."""
    query = name.strip()
    if not query:
        raise ValueError("location_empty")
    city, _, region = query.partition(",")
    response = requests.get(GEOCODE_URL, params={"name": city.strip(), "count": 10, "language": "en"},
                            headers=_HEADERS, timeout=timeout)
    response.raise_for_status()
    results = response.json().get("results") or []
    region = region.strip().lower()
    if region:
        narrowed = [r for r in results if region in " ".join(
            str(r.get(key) or "") for key in ("admin1", "country", "country_code")).lower()]
        results = narrowed or results
    if not results:
        raise ValueError("location_not_found")
    best = results[0]
    label = ", ".join(part for part in (best.get("name"), best.get("admin1"), best.get("country_code")) if part)
    return {"name": label, "latitude": float(best["latitude"]), "longitude": float(best["longitude"])}


def fetch_weather(place: Dict[str, Any], *, units: Optional[str] = None) -> Dict[str, Any]:
    """Forecast from the first weather service that answers.

    A service that just failed is skipped for a few minutes, so an outage costs
    one slow request rather than one per question.
    """
    units = units or _units()
    errors = []
    now = time.monotonic()
    ordered = sorted(_PROVIDERS, key=lambda item: _down_until.get(item[0], 0.0) > now)
    for name, fetch in ordered:
        try:
            report = fetch(place, units)
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as error:
            _down_until[name] = time.monotonic() + PROVIDER_RETRY_SECONDS
            errors.append(f"{name}: {type(error).__name__}")
            continue
        _down_until.pop(name, None)
        report["source"] = name
        return report
    raise requests.ConnectionError("no weather service answered (" + "; ".join(errors) + ")")


def _from_open_meteo(place: Dict[str, Any], units: str, *, timeout: float = 5.0) -> Dict[str, Any]:
    imperial = units == "imperial"
    response = requests.get(FORECAST_URL, headers=_HEADERS, timeout=timeout, params={
        "latitude": place["latitude"], "longitude": place["longitude"],
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m,precipitation",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,sunrise,sunset",
        "timezone": "auto", "forecast_days": 3,
        "temperature_unit": "fahrenheit" if imperial else "celsius",
        "wind_speed_unit": "mph" if imperial else "kmh",
        "precipitation_unit": "inch" if imperial else "mm",
    })
    response.raise_for_status()
    payload = response.json()
    current, daily = payload.get("current") or {}, payload.get("daily") or {}
    days = []
    for index, date in enumerate(daily.get("time") or []):
        def pick(key: str):
            values = daily.get(key) or []
            return values[index] if index < len(values) else None
        days.append({
            "date": date, "conditions": describe_code(pick("weather_code")),
            "high": pick("temperature_2m_max"), "low": pick("temperature_2m_min"),
            "rain_chance_percent": pick("precipitation_probability_max"),
            "sunrise": str(pick("sunrise") or "")[-5:], "sunset": str(pick("sunset") or "")[-5:],
        })
    return {
        "location": place["name"],
        "units": {"temperature": "°F" if imperial else "°C", "wind": "mph" if imperial else "km/h"},
        "now": {
            "conditions": describe_code(current.get("weather_code")),
            "temperature": current.get("temperature_2m"),
            "feels_like": current.get("apparent_temperature"),
            "humidity_percent": current.get("relative_humidity_2m"),
            "wind": current.get("wind_speed_10m"),
        },
        "days": days,
    }


def _clock(text: Any) -> str:
    """'06:39 AM' -> '06:39' (24-hour), matching the other service's times."""
    try:
        return datetime.strptime(str(text).strip(), "%I:%M %p").strftime("%H:%M")
    except ValueError:
        return str(text or "")


def _from_wttr(place: Dict[str, Any], units: str, *, timeout: float = 8.0) -> Dict[str, Any]:
    imperial = units == "imperial"
    response = requests.get(WTTR_URL.format(latitude=place["latitude"], longitude=place["longitude"]),
                            params={"format": "j1"}, headers=_HEADERS, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    current = payload["current_condition"][0]
    letter, speed = ("F", "Miles") if imperial else ("C", "Kmph")
    days = []
    for day in (payload.get("weather") or [])[:3]:
        hourly = day.get("hourly") or []
        midday = hourly[len(hourly) // 2] if hourly else {}
        sun = (day.get("astronomy") or [{}])[0]
        days.append({
            "date": day.get("date"),
            "conditions": str(((midday.get("weatherDesc") or [{}])[0]).get("value") or "unknown").strip().lower(),
            "high": float(day[f"maxtemp{letter}"]), "low": float(day[f"mintemp{letter}"]),
            "rain_chance_percent": max((int(hour.get("chanceofrain") or 0) for hour in hourly), default=None),
            "sunrise": _clock(sun.get("sunrise")), "sunset": _clock(sun.get("sunset")),
        })
    return {
        "location": place["name"],
        "units": {"temperature": "°F" if imperial else "°C", "wind": "mph" if imperial else "km/h"},
        "now": {
            "conditions": str(((current.get("weatherDesc") or [{}])[0]).get("value") or "unknown").strip().lower(),
            "temperature": float(current[f"temp_{letter}"]),
            "feels_like": float(current[f"FeelsLike{letter}"]),
            "humidity_percent": float(current["humidity"]),
            "wind": float(current[f"windspeed{speed}"]),
        },
        "days": days,
    }


_PROVIDERS = (("open-meteo", _from_open_meteo), ("wttr.in", _from_wttr))
_down_until: Dict[str, float] = {}


def weather_for(location: str = "", *, remember: bool = False, root: Optional[Path] = None) -> Dict[str, Any]:
    """Weather for a named place, or for the saved home location when none is given."""
    location = (location or "").strip()
    if location:
        place = geocode(location)
    else:
        place = home_location(root)
        if place is None:
            raise ValueError("home_location_unknown")
        if "latitude" not in place:
            place = geocode(place["name"])
            save_home_location(place, root)
    if remember and location:
        save_home_location(place, root)
    report = fetch_weather(place)
    report["is_home"] = bool(remember or not location)
    return report


def spoken_weather(report: Dict[str, Any], *, include_tomorrow: bool = False) -> str:
    now, unit = report["now"], "degrees"
    text = f"{now['conditions'].capitalize()} and {round(now['temperature'])} {unit} in {report['location'].split(',')[0]}"
    if now.get("feels_like") is not None and abs(now["feels_like"] - now["temperature"]) >= 4:
        text += f", feels like {round(now['feels_like'])}"
    days = report.get("days") or []
    if days:
        today = days[0]
        text += f". Today's high {round(today['high'])}, low {round(today['low'])}"
        chance = today.get("rain_chance_percent")
        if chance is not None and chance >= 30:
            text += f", {round(chance)} percent chance of rain"
    if include_tomorrow and len(days) > 1:
        tomorrow = days[1]
        text += f". Tomorrow: {tomorrow['conditions']}, {round(tomorrow['low'])} to {round(tomorrow['high'])}"
    return text + "."


def _get_weather(args: Dict[str, Any], _ctx: ToolContext) -> Dict[str, Any]:
    try:
        return weather_for(str(args.get("location") or ""), remember=bool(args.get("remember_as_home")))
    except requests.RequestException:
        raise RuntimeError("weather_service_unreachable") from None


def register_weather_tool(registry: ToolRegistry) -> None:
    registry.register(ToolDefinition(
        schema=ToolSchema(
            name="get_weather",
            description=(
                "Current weather and a three-day forecast. Leave location empty for the user's saved home "
                "location; pass a city (\"Austin, Texas\") for anywhere else. Set remember_as_home=true only "
                "when the user says that place is where they live."
            ),
            args_schema={"type": "object", "additionalProperties": False, "properties": {
                "location": {"type": "string", "maxLength": 120},
                "remember_as_home": {"type": "boolean"},
            }, "required": []},
        ),
        handler=_get_weather,
        summarize=lambda data: spoken_weather(data, include_tomorrow=True),
    ))
