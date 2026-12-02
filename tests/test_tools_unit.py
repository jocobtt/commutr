"""Unit tests for individual LLM tools.

Tests each tool independently with mocked dependencies.
"""

from unittest.mock import patch

import pytest

from src.services.llm_agent import AgenticLLM


class TestWeatherTool:
    """Unit tests for get_weather tool."""

    @pytest.mark.asyncio
    async def test_get_weather_success(self, patch_weather_client, patch_mapping_client):
        """Test get_weather returns proper format."""
        llm = AgenticLLM()

        result = await llm.get_weather("South Arlington, VA")

        # Check structure
        assert "temperature_f" in result
        assert "condition" in result
        assert "bike_impact" in result
        assert "walk_impact" in result
        assert "metro_impact" in result
        assert "recommendation" in result

        # Check types
        assert isinstance(result["temperature_f"], (int, float))
        assert isinstance(result["condition"], str)
        assert isinstance(result["bike_impact"], dict)

    @pytest.mark.asyncio
    async def test_get_weather_geocoding_failure(self, patch_weather_client):
        """Test get_weather handles geocoding failure."""
        llm = AgenticLLM()

        # Mock geocoding failure
        with patch("src.services.mapping.mapping_client.geocode", return_value=None):
            result = await llm.get_weather("Invalid Location")

        # Should return error
        assert "error" in result
        assert "geocode" in result["error"].lower()

    @pytest.mark.asyncio
    async def test_get_weather_api_failure(self, patch_mapping_client):
        """Test get_weather handles weather API failure."""
        llm = AgenticLLM()

        # Mock weather API failure
        with patch(
            "src.services.weather.weather_client.get_commute_weather_analysis",
            side_effect=Exception("API Error"),
        ):
            result = await llm.get_weather("South Arlington, VA")

        # Should return error with recommendation
        assert "error" in result
        assert "recommendation" in result


class TestTransitDelaysTool:
    """Unit tests for get_transit_delays tool."""

    @pytest.mark.asyncio
    async def test_get_transit_delays_no_delays(self):
        """Test get_transit_delays when no delays."""
        llm = AgenticLLM()

        # Mock no delays
        mock_delays = {
            "has_delays": False,
            "message": "All systems normal",
            "impact": "none",
            "incident_count": 0,
        }

        with patch(
            "src.services.wmata_helpers.arlington_reston_helper.check_delays_for_commute",
            return_value=mock_delays,
        ):
            result = await llm.get_transit_delays()

        assert result["has_delays"] is False
        assert result["impact"] == "none"
        assert result["incident_count"] == 0

    @pytest.mark.asyncio
    async def test_get_transit_delays_with_delays(self):
        """Test get_transit_delays when delays exist."""
        llm = AgenticLLM()

        # Mock delays
        mock_delays = {
            "has_delays": True,
            "message": "Silver Line: Minor delays",
            "impact": "minor",
            "incident_count": 1,
        }

        with patch(
            "src.services.wmata_helpers.arlington_reston_helper.check_delays_for_commute",
            return_value=mock_delays,
        ):
            result = await llm.get_transit_delays()

        assert result["has_delays"] is True
        assert result["impact"] == "minor"
        assert result["incident_count"] == 1

    @pytest.mark.asyncio
    async def test_get_transit_delays_api_failure(self):
        """Test get_transit_delays handles API failure gracefully."""
        llm = AgenticLLM()

        # Mock API failure
        with patch(
            "src.services.wmata_helpers.arlington_reston_helper.check_delays_for_commute",
            side_effect=Exception("API Error"),
        ):
            result = await llm.get_transit_delays()

        # Should return fallback data
        assert "has_delays" in result
        assert "message" in result
        assert result["impact"] == "unknown"


class TestSilverLineStatusTool:
    """get_silver_line_status is a deprecated alias for the trip-aware metro status."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", ["normal", "delays"])
    async def test_silver_line_status_delegates_to_trip_status(self, status):
        llm = AgenticLLM()
        trip_status = {"status": status, "incidents": 0, "next_trains": {}}

        with patch.object(llm, "get_trip_metro_status", return_value=trip_status) as trip:
            result = await llm.get_silver_line_status()

        trip.assert_awaited_once()
        assert result == trip_status


class TestRoutingTools:
    """Unit tests for routing tools (bike, drive, walk)."""

    @pytest.mark.asyncio
    async def test_get_bike_route(self, patch_mapping_client):
        """Test get_bike_route returns proper format."""
        llm = AgenticLLM()

        result = await llm.get_bike_route("Arlington, VA", "Reston, VA")

        assert "mode" in result
        assert result["mode"] == "bike"
        assert "duration_minutes" in result
        assert "distance_miles" in result
        assert isinstance(result["duration_minutes"], (int, float))

    @pytest.mark.asyncio
    async def test_get_driving_route(self, patch_mapping_client):
        """Test get_driving_route returns proper format."""
        llm = AgenticLLM()

        result = await llm.get_driving_route("Arlington, VA", "Reston, VA")

        assert "mode" in result
        assert result["mode"] == "drive"
        assert "duration_minutes" in result
        assert "distance_miles" in result

    @pytest.mark.asyncio
    async def test_get_walking_route(self, patch_mapping_client):
        """Test get_walking_route returns proper format."""
        llm = AgenticLLM()

        result = await llm.get_walking_route("Arlington, VA", "Reston, VA")

        assert "mode" in result
        assert result["mode"] == "walk"
        assert "duration_minutes" in result
        assert "distance_miles" in result

    @pytest.mark.asyncio
    async def test_routing_tool_geocoding_failure(self):
        """Test routing tools handle geocoding failure."""
        llm = AgenticLLM()

        # Mock geocoding failure
        with patch("src.services.mapping.mapping_client.geocode", return_value=None):
            result = await llm.get_bike_route("Invalid", "Location")

        assert "error" in result
        assert "geocode" in result["error"].lower()


class TestGetRouteOption:
    """Unit tests for get_route_option tool."""

    @pytest.mark.asyncio
    async def test_get_route_option_metro(self):
        """Test get_route_option for metro."""
        llm = AgenticLLM()

        result = await llm.get_route_option("metro")

        assert result["mode"] == "metro"
        assert "duration_minutes" in result
        assert "segments" in result
        assert "reliability" in result

    @pytest.mark.asyncio
    async def test_get_route_option_drive(self):
        """Test get_route_option for driving."""
        llm = AgenticLLM()

        result = await llm.get_route_option("drive")

        assert result["mode"] == "drive"
        assert "duration_minutes" in result

    @pytest.mark.asyncio
    async def test_get_route_option_bike_metro(self):
        """Test get_route_option for bike+metro hybrid."""
        llm = AgenticLLM()

        result = await llm.get_route_option("bike_metro")

        assert result["mode"] == "bike+metro"
        assert result["weather_dependent"] is True
        assert "segments" in result

    @pytest.mark.asyncio
    async def test_get_route_option_invalid(self):
        """Test get_route_option with invalid mode."""
        llm = AgenticLLM()

        result = await llm.get_route_option("invalid_mode")

        # Should return empty dict
        assert result == {}


class TestTrafficData:
    """Unit tests for get_traffic_data tool."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("traffic_mins", "expected"), [(32, "light"), (40, "moderate"), (55, "heavy")]
    )
    async def test_get_traffic_data_classifies_delay(self, traffic_mins, expected):
        llm = AgenticLLM()
        route = {
            "duration_minutes": 30,
            "duration_in_traffic_minutes": traffic_mins,
            "distance_miles": 12.0,
        }

        with (
            patch("src.services.mapping.mapping_client.geocode", return_value=(38.9, -77.2)),
            patch("src.services.mapping.mapping_client.get_directions", return_value=route),
        ):
            result = await llm.get_traffic_data()

        corridor = result["commute_corridor"]
        assert corridor["status"] == expected
        assert corridor["delay_minutes"] == traffic_mins - 30

    @pytest.mark.asyncio
    async def test_get_traffic_data_unknown_when_geocoding_fails(self):
        llm = AgenticLLM()

        with patch("src.services.mapping.mapping_client.geocode", return_value=None):
            result = await llm.get_traffic_data()

        assert result["commute_corridor"]["status"] == "unknown"


class TestToolIntegration:
    """Integration tests for tool combinations."""

    @pytest.mark.asyncio
    async def test_all_tools_callable(self):
        """Test that all tools can be called without errors."""
        llm = AgenticLLM()

        # Get list of all registered tools
        tools = llm.tools

        # Check that key tools are registered
        expected_tools = [
            "get_weather",
            "get_transit_delays",
            "get_silver_line_status",
            "get_bike_route",
            "get_driving_route",
            "get_walking_route",
        ]

        for tool_name in expected_tools:
            assert tool_name in tools, f"Tool {tool_name} not registered"

    @pytest.mark.asyncio
    async def test_tool_error_handling(self):
        """Test that tools handle errors gracefully."""
        llm = AgenticLLM()

        # All tools should return dicts, even on error
        tools_to_test = [
            ("get_weather", ["Invalid Location"]),
            ("get_transit_delays", []),
            ("get_silver_line_status", []),
        ]

        for tool_name, args in tools_to_test:
            with patch("src.services.mapping.mapping_client.geocode", return_value=None):
                try:
                    result = await llm.tools[tool_name](*args)
                    assert isinstance(result, dict), f"{tool_name} didn't return dict"
                except Exception as e:
                    pytest.fail(f"{tool_name} raised unexpected exception: {e}")
