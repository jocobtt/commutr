"""Unit tests for route optimizer with mocked dependencies."""

from unittest.mock import patch

import pytest

from src.routing.optimizer import RouteOptimizer


class TestRouteOptimizerInitialization:
    """Test route optimizer initialization."""

    def test_optimizer_initialization(self):
        """Test optimizer initializes correctly."""
        optimizer = RouteOptimizer()

        assert optimizer.llm is not None


class TestGetOptimalRoute:
    """Test get_optimal_route with fallback chain."""

    @pytest.mark.asyncio
    async def test_optimal_route_llm_success(self, mock_llm_response):
        """Test optimal route when LLM succeeds (fallback level 1)."""
        optimizer = RouteOptimizer()

        # Mock successful LLM response
        llm_result = {
            "recommendation": {"route_type": "metro"},
            "tool_results": {},
        }

        with patch.object(optimizer.llm, "optimize_route", return_value=llm_result):
            result = await optimizer.get_optimal_route(
                origin="South Arlington, VA",
                destination="Reston, VA",
            )

        # Should use agentic_llm method
        assert "recommended_route" in result
        assert "method" in result
        assert result["method"] == "agentic_llm"
        assert result["agentic"] is True

    @pytest.mark.asyncio
    async def test_optimal_route_llm_fails_heuristic_succeeds(self):
        """Test optimal route when LLM fails but heuristic succeeds."""
        optimizer = RouteOptimizer()

        # Mock LLM failure
        with patch.object(optimizer.llm, "optimize_route", side_effect=Exception("LLM Error")):
            # Mock successful heuristic
            with patch.object(
                optimizer, "_get_weather_data", return_value={"precipitation_probability": 10}
            ):
                with patch.object(optimizer, "_get_transit_disruptions", return_value=[]):
                    result = await optimizer.get_optimal_route(
                        origin="Arlington",
                        destination="Reston",
                    )

        # Should use heuristic method
        assert result["method"] == "heuristic"
        assert result["agentic"] is False
        assert "heuristic_analysis" in result

    @pytest.mark.asyncio
    async def test_optimal_route_all_fail_except_default(self):
        """Test optimal route when only default fallback succeeds."""
        optimizer = RouteOptimizer()

        # Mock LLM failure
        with patch.object(optimizer.llm, "optimize_route", side_effect=Exception("LLM Error")):
            # Mock heuristic failure
            with patch.object(
                optimizer, "_get_weather_data", side_effect=Exception("Weather API down")
            ):
                result = await optimizer.get_optimal_route(
                    origin="Arlington",
                    destination="Reston",
                )

        # Should use default metro method
        assert result["method"] == "default_metro"
        assert result["agentic"] is False


class TestAgenticLLMRoute:
    """Test _agentic_llm_route method."""

    @pytest.mark.asyncio
    async def test_agentic_llm_route_success(self, mock_llm_response, morning_rush_time):
        """Test agentic LLM route succeeds."""
        optimizer = RouteOptimizer()

        llm_result = {
            "recommendation": {"route_type": "metro"},
            "tool_results": {},
        }

        with patch.object(optimizer.llm, "optimize_route", return_value=llm_result):
            result = await optimizer._agentic_llm_route(
                origin="Arlington",
                destination="Reston",
                departure=morning_rush_time,
            )

        assert result["method"] == "agentic_llm"
        assert result["agentic"] is True
        assert "recommended_route" in result
        assert "llm_analysis" in result

    @pytest.mark.asyncio
    async def test_agentic_llm_route_none_recommendation(self, morning_rush_time):
        """An empty recommendation is rejected rather than passed off as an agentic decision."""
        optimizer = RouteOptimizer()

        # Key exists but value is None — must not crash guardrails.validate()
        llm_result = {
            "recommendation": None,
            "tool_results": None,
        }

        with patch.object(optimizer.llm, "optimize_route", return_value=llm_result):
            with pytest.raises(ValueError, match="did not produce a recommendation"):
                await optimizer._agentic_llm_route(
                    origin="Arlington",
                    destination="Reston",
                    departure=morning_rush_time,
                )

    @pytest.mark.asyncio
    async def test_agentic_llm_route_non_dict_recommendation(self, morning_rush_time):
        """A non-dict recommendation is rejected rather than passed off as an agentic decision."""
        optimizer = RouteOptimizer()

        # Non-dict values should be normalized to {} before validation
        llm_result = {
            "recommendation": "metro",
            "tool_results": ["some", "list"],
        }

        with patch.object(optimizer.llm, "optimize_route", return_value=llm_result):
            with pytest.raises(ValueError, match="did not produce a recommendation"):
                await optimizer._agentic_llm_route(
                    origin="Arlington",
                    destination="Reston",
                    departure=morning_rush_time,
                )

    @pytest.mark.asyncio
    async def test_agentic_llm_route_failure(self, morning_rush_time):
        """Test agentic LLM route fails and raises exception."""
        optimizer = RouteOptimizer()

        with patch.object(optimizer.llm, "optimize_route", side_effect=Exception("LLM Error")):
            with pytest.raises(Exception):
                await optimizer._agentic_llm_route(
                    origin="Arlington",
                    destination="Reston",
                    departure=morning_rush_time,
                )


class TestHeuristicRoute:
    """Test _heuristic_route method."""

    @pytest.mark.asyncio
    async def test_heuristic_route_normal_conditions(self, morning_rush_time):
        """Test heuristic route with normal conditions."""
        optimizer = RouteOptimizer()

        # Mock normal weather and no disruptions
        with (
            patch.object(
                optimizer,
                "_get_weather_data",
                return_value={"precipitation_probability": 10},
            ),
            patch.object(optimizer, "_get_transit_disruptions", return_value=[]),
        ):
            result = await optimizer._heuristic_route(
                origin="Arlington",
                destination="Reston",
                departure=morning_rush_time,
                preferences=None,
            )

        assert result["method"] == "heuristic"
        assert "heuristic_analysis" in result
        assert result["heuristic_analysis"]["route_type"] == "metro"
        assert "Normal conditions" in result["heuristic_analysis"]["reasoning"]

    @pytest.mark.asyncio
    async def test_heuristic_route_heavy_rain(self, morning_rush_time):
        """Test heuristic route with heavy rain."""
        optimizer = RouteOptimizer()

        # Mock heavy rain, no metro delays
        with (
            patch.object(
                optimizer,
                "_get_weather_data",
                return_value={"precipitation_probability": 80},
            ),
            patch.object(optimizer, "_get_transit_disruptions", return_value=[]),
        ):
            result = await optimizer._heuristic_route(
                origin="Arlington",
                destination="Reston",
                departure=morning_rush_time,
                preferences=None,
            )

        # Should recommend metro due to rain
        assert result["heuristic_analysis"]["route_type"] == "metro"
        assert "rain" in result["heuristic_analysis"]["reasoning"].lower()

    @pytest.mark.asyncio
    async def test_heuristic_route_metro_delays(self, morning_rush_time):
        """Test heuristic route with metro delays."""
        optimizer = RouteOptimizer()

        # Mock good weather but metro delays
        with (
            patch.object(
                optimizer,
                "_get_weather_data",
                return_value={"precipitation_probability": 10},
            ),
            patch.object(
                optimizer,
                "_get_transit_disruptions",
                return_value=[{"line": "Silver", "description": "Delays"}],
            ),
        ):
            result = await optimizer._heuristic_route(
                origin="Arlington",
                destination="Reston",
                departure=morning_rush_time,
                preferences=None,
            )

        # Should recommend driving due to delays
        assert result["heuristic_analysis"]["route_type"] == "drive"
        assert "delay" in result["heuristic_analysis"]["reasoning"].lower()

    @pytest.mark.asyncio
    async def test_heuristic_route_rain_and_delays(self, morning_rush_time):
        """Test heuristic route with both rain and metro delays."""
        optimizer = RouteOptimizer()

        # Mock heavy rain AND metro delays
        with (
            patch.object(
                optimizer,
                "_get_weather_data",
                return_value={"precipitation_probability": 80},
            ),
            patch.object(
                optimizer,
                "_get_transit_disruptions",
                return_value=[{"line": "Silver"}],
            ),
        ):
            result = await optimizer._heuristic_route(
                origin="Arlington",
                destination="Reston",
                departure=morning_rush_time,
                preferences=None,
            )

        # Should recommend driving (both conditions bad)
        assert result["heuristic_analysis"]["route_type"] == "drive"


class TestDefaultMetroRoute:
    """Test _default_metro_route method."""

    @pytest.mark.asyncio
    async def test_default_metro_route_always_succeeds(self):
        """Test default metro route never fails."""
        optimizer = RouteOptimizer()

        # Should always succeed, even with no external data
        result = await optimizer._default_metro_route(
            origin="Arlington",
            destination="Reston",
        )

        assert result["method"] == "default_metro"
        assert result["agentic"] is False
        assert "recommended_route" in result
        assert result["recommended_route"]["mode"] == "metro"

    @pytest.mark.asyncio
    async def test_default_metro_route_no_api_calls(self):
        """Test default metro route makes no external API calls."""
        optimizer = RouteOptimizer()

        # Patch all external services to fail
        with (
            patch(
                "src.services.weather.weather_client.get_current_weather",
                side_effect=Exception("Should not call"),
            ),
            patch(
                "src.services.wmata.wmata_client.get_rail_incidents",
                side_effect=Exception("Should not call"),
            ),
        ):
            # Should still succeed without calling any external APIs
            result = await optimizer._default_metro_route(
                origin="Arlington",
                destination="Reston",
            )

        assert result["method"] == "default_metro"


class TestGetRouteDetails:
    """Test _get_route_details method."""

    @pytest.mark.asyncio
    async def test_get_route_details_metro(self):
        """Test getting metro route details."""
        optimizer = RouteOptimizer()

        result = await optimizer._get_route_details("metro", "Arlington", "Reston")

        assert result["mode"] == "metro"
        assert "duration_minutes" in result
        assert "segments" in result
        assert "cost_usd" in result

    @pytest.mark.asyncio
    async def test_get_route_details_drive(self):
        """Test getting drive route details."""
        optimizer = RouteOptimizer()

        result = await optimizer._get_route_details("drive", "Arlington", "Reston")

        assert result["mode"] == "drive"
        assert "duration_minutes" in result

    @pytest.mark.asyncio
    async def test_get_route_details_bike_metro(self):
        """Test getting bike+metro route details."""
        optimizer = RouteOptimizer()

        result = await optimizer._get_route_details("bike_metro", "Arlington", "Reston")

        assert result["mode"] == "hybrid"
        assert result["weather_dependent"] is True

    @pytest.mark.asyncio
    async def test_get_route_details_invalid_defaults_to_metro(self):
        """Test invalid route type defaults to metro."""
        optimizer = RouteOptimizer()

        result = await optimizer._get_route_details("invalid_type", "Arlington", "Reston")

        # Should return metro as default
        assert result["mode"] == "metro"


class TestFallbackChainIntegration:
    """Test the complete fallback chain."""

    @pytest.mark.asyncio
    async def test_fallback_chain_level1_success(self, morning_rush_time):
        """Test fallback chain stops at level 1 (LLM) on success."""
        optimizer = RouteOptimizer()

        llm_result = {
            "recommendation": {"route_type": "metro"},
            "tool_results": {},
        }

        heuristic_called = False
        default_called = False

        async def mock_heuristic(*args, **kwargs):
            nonlocal heuristic_called
            heuristic_called = True
            return {"method": "heuristic"}

        async def mock_default(*args, **kwargs):
            nonlocal default_called
            default_called = True
            return {"method": "default"}

        with patch.object(optimizer.llm, "optimize_route", return_value=llm_result):
            with patch.object(optimizer, "_heuristic_route", side_effect=mock_heuristic):
                with patch.object(optimizer, "_default_metro_route", side_effect=mock_default):
                    result = await optimizer.get_optimal_route(
                        origin="Arlington",
                        destination="Reston",
                        departure_time=morning_rush_time,
                    )

        # Should only call level 1
        assert result["method"] == "agentic_llm"
        assert not heuristic_called
        assert not default_called

    @pytest.mark.asyncio
    async def test_fallback_chain_level2_success(self, morning_rush_time):
        """Test fallback chain falls to level 2 (heuristic) when LLM fails."""
        optimizer = RouteOptimizer()

        heuristic_called = False
        default_called = False

        async def mock_heuristic(*args, **kwargs):
            nonlocal heuristic_called
            heuristic_called = True
            return {
                "method": "heuristic",
                "recommended_route": {"mode": "metro"},
                "heuristic_analysis": {},
                "agentic": False,
            }

        async def mock_default(*args, **kwargs):
            nonlocal default_called
            default_called = True
            return {"method": "default"}

        with patch.object(optimizer.llm, "optimize_route", side_effect=Exception("LLM failed")):
            with patch.object(optimizer, "_heuristic_route", side_effect=mock_heuristic):
                with patch.object(optimizer, "_default_metro_route", side_effect=mock_default):
                    with patch.object(optimizer, "_get_weather_data", return_value={}):
                        with patch.object(optimizer, "_get_transit_disruptions", return_value=[]):
                            result = await optimizer.get_optimal_route(
                                origin="Arlington",
                                destination="Reston",
                                departure_time=morning_rush_time,
                            )

        # Should call level 1 and 2, but not 3
        assert result["method"] == "heuristic"
        assert heuristic_called
        assert not default_called


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
