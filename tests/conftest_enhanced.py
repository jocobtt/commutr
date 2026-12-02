"""Enhanced pytest configuration with mocking fixtures for unit tests.

This extends the basic conftest.py with additional fixtures for:
- Mocking external APIs (WMATA, Weather, LLM)
- Creating test data
- Mocking HTTP responses
"""

from datetime import datetime
from unittest.mock import AsyncMock, patch

import pytest

# ============================================================================
# Mock Data Fixtures
# ============================================================================


@pytest.fixture
def mock_weather_data():
    """Mock weather API response."""
    return {
        "temperature_f": 65.0,
        "feels_like_f": 63.0,
        "condition": "clear",
        "description": "Clear sky",
        "humidity_percent": 60,
        "wind_speed_mph": 8.0,
        "precipitation_probability": 10,
        "bike_impact": {
            "status": "good",
            "reason": "Perfect conditions for biking",
        },
        "walk_impact": {
            "status": "good",
            "reason": "Comfortable for walking",
        },
        "metro_impact": {
            "status": "neutral",
            "reason": "Weather doesn't affect metro",
        },
        "recommendation": "Great weather for bike+metro option",
        "weather_penalty": 1.0,
    }


@pytest.fixture
def mock_wmata_trains():
    """Mock WMATA train predictions."""
    return {
        "Trains": [
            {
                "Car": "6",
                "Destination": "Wiehle",
                "DestinationCode": "N06",
                "DestinationName": "Wiehle-Reston East",
                "Group": "1",
                "Line": "SV",
                "LocationCode": "C07",
                "LocationName": "Pentagon City",
                "Min": "5",
            },
            {
                "Car": "8",
                "Destination": "Wiehle",
                "DestinationCode": "N06",
                "DestinationName": "Wiehle-Reston East",
                "Group": "1",
                "Line": "SV",
                "LocationCode": "C07",
                "LocationName": "Pentagon City",
                "Min": "12",
            },
        ]
    }


@pytest.fixture
def mock_wmata_incidents():
    """Mock WMATA incidents response."""
    return {
        "Incidents": [
            {
                "IncidentID": "123",
                "Description": "Silver Line: Minor delays due to track work at Wiehle",
                "IncidentType": "Delay",
                "LinesAffected": "SV;",
                "DateUpdated": "2026-01-10T08:00:00",
            }
        ]
    }


@pytest.fixture
def mock_llm_response():
    """Mock LLM JSON response."""
    return {
        "thinking": {
            "situation_analysis": "Morning rush hour, clear weather",
            "data_gathered": "Weather good, Metro normal, Traffic moderate",
            "options_considered": "Metro, Drive, Bike+Metro",
            "trade_offs": "Metro is reliable, Drive is faster",
            "decision_reasoning": "Metro chosen for reliability",
        },
        "tools_to_use": ["get_weather", "get_silver_line_status"],
        "recommendation": {
            "route_type": "metro",
            "specific_route": "Pentagon City to Wiehle-Reston East via Silver Line",
            "estimated_time_minutes": 45,
            "reasoning": "Normal service, predictable timing",
            "confidence": "high",
            "confidence_explanation": "No delays, good weather, rush hour timing known",
        },
        "backup_plan": {
            "alternative_route": "Drive via I-66",
            "trigger_condition": "If delays exceed 15 minutes",
        },
        "warnings": [],
    }


@pytest.fixture
def mock_route_details():
    """Mock route details response."""
    return {
        "id": "metro_silver",
        "name": "Metro Silver Line",
        "mode": "metro",
        "duration_minutes": 45,
        "segments": [
            {
                "mode": "walk",
                "duration_minutes": 10,
                "distance_miles": 0.5,
                "description": "Walk to Pentagon City Metro",
            },
            {
                "mode": "metro",
                "line": "Silver Line",
                "duration_minutes": 35,
                "from_station": "Pentagon City",
                "to_station": "Wiehle-Reston East",
                "next_departure_minutes": 5,
            },
        ],
        "cost_usd": 6.50,
        "reliability": "high",
    }


# ============================================================================
# Mock API Client Fixtures
# ============================================================================


@pytest.fixture
def mock_weather_client(mock_weather_data):
    """Mock WeatherClient with canned responses."""
    client = AsyncMock()
    client.get_current_weather = AsyncMock(return_value=mock_weather_data)
    client.get_commute_weather_analysis = AsyncMock(return_value=mock_weather_data)
    client.health_check = AsyncMock(return_value=True)
    return client


@pytest.fixture
def mock_wmata_client(mock_wmata_trains, mock_wmata_incidents):
    """Mock WMATAClient with canned responses."""
    client = AsyncMock()
    client.get_rail_predictions = AsyncMock(return_value=mock_wmata_trains)
    client.get_rail_incidents = AsyncMock(return_value=mock_wmata_incidents)
    client.check_line_status = AsyncMock(
        return_value={
            "line": "SV",
            "status": "normal",
            "incidents": [],
            "incident_count": 0,
        }
    )
    client.get_next_trains_for_line = AsyncMock(return_value=mock_wmata_trains["Trains"])
    return client


@pytest.fixture
def mock_mapping_client():
    """Mock MappingClient with canned responses."""
    client = AsyncMock()
    client.geocode = AsyncMock(return_value=(38.8578, -77.0875))  # Arlington coords
    client.get_directions = AsyncMock(
        return_value={
            "duration_minutes": 30.0,
            "distance_miles": 15.0,
            "alternatives": [],
        }
    )
    return client


@pytest.fixture
def mock_llm_client(mock_llm_response):
    """Mock LLM client with canned responses."""
    client = AsyncMock()
    client.generate = AsyncMock(return_value=mock_llm_response)
    return client


# ============================================================================
# Patch Fixtures (for dependency injection)
# ============================================================================


@pytest.fixture
def patch_weather_client(mock_weather_client):
    """Patch the global weather_client."""
    with patch("src.services.weather.weather_client", mock_weather_client):
        yield mock_weather_client


@pytest.fixture
def patch_wmata_client(mock_wmata_client):
    """Patch the global wmata_client."""
    with patch("src.services.wmata.wmata_client", mock_wmata_client):
        yield mock_wmata_client


@pytest.fixture
def patch_mapping_client(mock_mapping_client):
    """Patch the global mapping_client."""
    with patch("src.services.mapping.mapping_client", mock_mapping_client):
        yield mock_mapping_client


# ============================================================================
# Time/Date Fixtures
# ============================================================================


@pytest.fixture
def morning_rush_time():
    """8:00 AM on a Tuesday (morning rush hour)."""
    return datetime(2026, 1, 13, 8, 0, 0)  # Tuesday


@pytest.fixture
def evening_rush_time():
    """5:30 PM on a Tuesday (evening rush hour)."""
    return datetime(2026, 1, 13, 17, 30, 0)  # Tuesday


@pytest.fixture
def off_peak_time():
    """10:00 AM on a Wednesday (off-peak)."""
    return datetime(2026, 1, 14, 10, 0, 0)  # Wednesday


@pytest.fixture
def weekend_time():
    """11:00 AM on a Saturday (weekend)."""
    return datetime(2026, 1, 17, 11, 0, 0)  # Saturday


# ============================================================================
# Test Data Builders
# ============================================================================


@pytest.fixture
def build_weather_scenario():
    """Factory fixture for creating weather test scenarios."""

    def _build(
        condition: str = "clear",
        temp_f: float = 70.0,
        precipitation_prob: int = 0,
        wind_mph: float = 5.0,
    ):
        return {
            "temperature_f": temp_f,
            "feels_like_f": temp_f - 2.0,
            "condition": condition,
            "description": f"{condition.title()} conditions",
            "humidity_percent": 60,
            "wind_speed_mph": wind_mph,
            "precipitation_probability": precipitation_prob,
            "weather_penalty": 1.0 if condition == "clear" else 1.3,
        }

    return _build


@pytest.fixture
def build_metro_incident():
    """Factory fixture for creating metro incident test scenarios."""

    def _build(
        line: str = "SV",
        severity: str = "minor",
        description: str = "Minor delays",
    ):
        return {
            "IncidentID": "123",
            "Description": description,
            "IncidentType": "Delay" if severity == "minor" else "Alert",
            "LinesAffected": f"{line};",
            "DateUpdated": datetime.now().isoformat(),
        }

    return _build


# ============================================================================
# Async Test Helpers
# ============================================================================


@pytest.fixture
def async_return():
    """Helper to create async functions that return a value."""

    def _async_return(value):
        async def _inner(*args, **kwargs):
            return value

        return _inner

    return _async_return


@pytest.fixture
def async_raise():
    """Helper to create async functions that raise an exception."""

    def _async_raise(exception):
        async def _inner(*args, **kwargs):
            raise exception

        return _inner

    return _async_raise


# ============================================================================
# Circuit Breaker Reset
# ============================================================================


@pytest.fixture(autouse=True)
def reset_circuit_breakers():
    """Reset all circuit breakers before each test."""
    from src.utils.circuit_breaker import CircuitBreaker

    CircuitBreaker.reset_all()
    yield
    CircuitBreaker.reset_all()
