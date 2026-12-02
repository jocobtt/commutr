"""Offline data for demo mode. Plain data, no logic, so it is easy to review and extend."""

from typing import Literal

from src.services.weather import WeatherCondition

WeatherScenario = Literal["clear", "rain", "snow", "storm", "cold", "windy"]

# What the weather provider's current conditions look like for each scenario.
WEATHER: dict[str, dict] = {
    "clear": dict(
        condition=WeatherCondition.CLEAR,
        description="Clear sky",
        temperature_f=68,
        feels_like_f=68,
        wind_speed_mph=6,
        humidity_percent=45,
        precip=0,
    ),
    "rain": dict(
        condition=WeatherCondition.RAIN,
        description="Steady rain",
        temperature_f=58,
        feels_like_f=55,
        wind_speed_mph=10,
        humidity_percent=92,
        precip=90,
    ),
    "snow": dict(
        condition=WeatherCondition.SNOW,
        description="Light snow",
        temperature_f=28,
        feels_like_f=20,
        wind_speed_mph=12,
        humidity_percent=85,
        precip=80,
    ),
    "storm": dict(
        condition=WeatherCondition.STORM,
        description="Thunderstorms",
        temperature_f=72,
        feels_like_f=72,
        wind_speed_mph=25,
        humidity_percent=88,
        precip=95,
    ),
    "cold": dict(
        condition=WeatherCondition.CLEAR,
        description="Clear and very cold",
        temperature_f=18,
        feels_like_f=8,
        wind_speed_mph=8,
        humidity_percent=40,
        precip=0,
    ),
    "windy": dict(
        condition=WeatherCondition.CLEAR,
        description="Clear and windy",
        temperature_f=55,
        feels_like_f=48,
        wind_speed_mph=32,
        humidity_percent=50,
        precip=0,
    ),
}

# A rail incident, in WMATA's Incidents.svc shape. Included when the "alerts" switch is on.
ORANGE_LINE_DELAY = {
    "IncidentID": "demo-0001",
    "IncidentType": "Delay",
    "LinesAffected": "OR;",
    "Description": (
        "Orange Line: Delays between Vienna and West Falls Church due to a disabled train."
    ),
    "DateUpdated": "2026-01-13T08:00:00",
}

# Places that are not Metro stations (stations resolve from the bundled snapshot).
LANDMARKS: dict[str, tuple[float, float]] = {
    "reston town center": (38.9586, -77.3570),
    "tysons corner center": (38.9177, -77.2217),
    "national mall": (38.8895, -77.0353),
    "georgetown": (38.9097, -77.0654),
    "capitol hill": (38.8899, -77.0091),
    "the wharf": (38.8786, -77.0238),
    "dulles airport": (38.9531, -77.4565),
    "ballston quarter": (38.8820, -77.1118),
}

# Rough speeds for the directions stand-in (mph) and how much longer than a straight line
# the real network is.
SPEED_MPH = {"walking": 3.1, "bicycling": 10.0, "driving": 24.0}
DETOUR = {"walking": 1.25, "bicycling": 1.3, "driving": 1.35}
