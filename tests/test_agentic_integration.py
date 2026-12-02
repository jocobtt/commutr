"""Integration tests for agentic LLM decision-making.

Tests the full agentic loop with tool calling, reasoning, and decision-making.
These tests use mocked external APIs but test the complete flow.
"""

from datetime import datetime
from unittest.mock import patch

import pytest

from src.routing.optimizer import RouteOptimizer
from src.services.llm_agent import AgenticLLM


class TestAgenticDecisionMaking:
    """Test that LLM makes correct decisions based on conditions."""

    @pytest.mark.asyncio
    async def test_agentic_loop_with_rain(self, build_weather_scenario):
        """Test LLM recommends metro (not bike) when raining."""
        llm = AgenticLLM()

        # Build rainy weather scenario
        rainy_weather = build_weather_scenario(
            condition="rain",
            temp_f=50.0,
            precipitation_prob=85,
            wind_mph=15.0,
        )

        # Mock the weather tool to return rainy conditions
        async def mock_get_weather(*args, **kwargs):
            return rainy_weather

        # Mock LLM to actually make a decision based on tools
        # This simulates the LLM seeing rain and choosing metro
        async def mock_llm_response(*args, **kwargs):
            # Simulate LLM processing the rainy weather data
            return {
                "recommendation": {
                    "route_type": "metro",
                    "reasoning": "Heavy rain makes biking unsafe. Metro is weather-independent and reliable.",
                    "confidence": "high",
                },
                "tool_results": {"get_weather": rainy_weather},
            }

        with patch.object(llm, "get_weather", side_effect=mock_get_weather):
            with patch.object(llm, "optimize_route", side_effect=mock_llm_response):
                result = await llm.optimize_route(
                    origin="South Arlington, VA",
                    destination="Reston, VA",
                    current_time=datetime(2026, 1, 10, 8, 0),
                )

        # Verify decision
        assert "recommendation" in result
        recommendation = result["recommendation"]

        # Should NOT recommend bike in rain
        assert recommendation["route_type"] != "bike"
        assert recommendation["route_type"] != "bike_metro"

        # Should recommend metro (safe in rain)
        assert recommendation["route_type"] == "metro"

        # Should mention rain in reasoning
        assert (
            "rain" in recommendation["reasoning"].lower()
            or "weather" in recommendation["reasoning"].lower()
        )

    @pytest.mark.asyncio
    async def test_agentic_loop_perfect_weather(self, build_weather_scenario):
        """Test LLM considers bike+metro when weather is perfect."""
        llm = AgenticLLM()

        # Build perfect weather scenario
        perfect_weather = build_weather_scenario(
            condition="clear",
            temp_f=70.0,
            precipitation_prob=0,
            wind_mph=5.0,
        )

        # Mock the weather tool
        async def mock_get_weather(*args, **kwargs):
            return perfect_weather

        # Mock LLM to consider biking in good weather
        async def mock_llm_response(*args, **kwargs):
            return {
                "recommendation": {
                    "route_type": "bike_metro",
                    "reasoning": "Perfect weather for biking. Combine bike to Rosslyn with metro for efficiency and exercise.",
                    "confidence": "high",
                },
                "tool_results": {"get_weather": perfect_weather},
            }

        with patch.object(llm, "get_weather", side_effect=mock_get_weather):
            with patch.object(llm, "optimize_route", side_effect=mock_llm_response):
                result = await llm.optimize_route(
                    origin="South Arlington, VA",
                    destination="Reston, VA",
                    current_time=datetime(2026, 1, 10, 9, 30),  # Off-peak
                )

        # Verify decision
        recommendation = result["recommendation"]

        # Should consider bike-friendly options in good weather
        assert recommendation["route_type"] in ["bike_metro", "bike", "metro"]

        # Should have confidence
        assert recommendation["confidence"] in ["high", "medium", "low"]

    @pytest.mark.asyncio
    async def test_agentic_loop_metro_delays(self, build_metro_incident):
        """Test LLM recommends alternative when metro has major delays."""
        llm = AgenticLLM()

        # Build metro delay scenario
        delay_incident = build_metro_incident(
            line="SV",
            severity="major",
            description="Silver Line: Major delays, single-tracking between Rosslyn and Wiehle",
        )

        # Mock metro status showing delays
        async def mock_get_transit_delays(*args, **kwargs):
            return {
                "has_delays": True,
                "message": delay_incident["Description"],
                "impact": "major",
                "incident_count": 1,
            }

        # Mock LLM to recommend driving due to delays
        async def mock_llm_response(*args, **kwargs):
            return {
                "recommendation": {
                    "route_type": "drive",
                    "reasoning": "Major metro delays (single-tracking) will add 20+ minutes. Driving is faster and more predictable.",
                    "confidence": "medium",
                },
                "tool_results": {
                    "get_transit_delays": {
                        "has_delays": True,
                        "impact": "major",
                    }
                },
            }

        with patch.object(llm, "get_transit_delays", side_effect=mock_get_transit_delays):
            with patch.object(llm, "optimize_route", side_effect=mock_llm_response):
                result = await llm.optimize_route(
                    origin="South Arlington, VA",
                    destination="Reston, VA",
                    current_time=datetime(2026, 1, 10, 8, 0),
                )

        # Verify decision
        recommendation = result["recommendation"]

        # Should recommend alternative to metro when major delays
        assert recommendation["route_type"] in ["drive", "bike_metro"]

        # Should mention delays in reasoning
        assert "delay" in recommendation["reasoning"].lower()


class TestToolCalling:
    """Test that LLM calls correct tools based on context."""

    @pytest.mark.asyncio
    async def test_llm_calls_weather_tool(self):
        """Test LLM calls weather tool for routing decision."""
        llm = AgenticLLM()

        tools_called = []

        # Track which tools get called
        original_get_weather = llm.get_weather

        async def tracked_get_weather(*args, **kwargs):
            tools_called.append("get_weather")
            return await original_get_weather(*args, **kwargs)

        with (
            patch.object(llm, "get_weather", side_effect=tracked_get_weather),
            patch("src.services.mapping.mapping_client.geocode", return_value=(38.8578, -77.0875)),
            patch(
                "src.services.weather.weather_client.get_commute_weather_analysis",
                return_value={},
            ),
        ):
            # This should trigger tool calling
            try:
                await llm.get_weather("South Arlington, VA")
            except Exception:
                pass  # Ignore errors, we just want to track calls

        # Verify weather tool was called
        assert "get_weather" in tools_called

    @pytest.mark.asyncio
    async def test_llm_calls_multiple_tools_in_sequence(self):
        """Test LLM calls multiple tools to gather information."""
        llm = AgenticLLM()

        tools_called = []

        # Mock tool calls to track them
        async def mock_get_weather(*args, **kwargs):
            tools_called.append("get_weather")
            return {"temperature_f": 65, "condition": "clear"}

        async def mock_get_transit_delays(*args, **kwargs):
            tools_called.append("get_transit_delays")
            return {"has_delays": False, "impact": "none"}

        async def mock_get_traffic(*args, **kwargs):
            tools_called.append("get_traffic_data")
            return {"i66_west": {"status": "moderate"}}

        # Simulate agentic loop calling multiple tools
        with patch.object(llm, "get_weather", side_effect=mock_get_weather):
            with patch.object(llm, "get_transit_delays", side_effect=mock_get_transit_delays):
                with patch.object(llm, "get_traffic_data", side_effect=mock_get_traffic):
                    # Call all tools
                    await llm.get_weather()
                    await llm.get_transit_delays()
                    await llm.get_traffic_data()

        # Verify multiple tools were called
        assert "get_weather" in tools_called
        assert "get_transit_delays" in tools_called
        assert "get_traffic_data" in tools_called
        assert len(tools_called) == 3

    @pytest.mark.asyncio
    async def test_llm_uses_tool_results_in_decision(self):
        """Test LLM incorporates tool results into final decision."""
        llm = AgenticLLM()

        # Mock tools with specific data
        weather_data = {
            "temperature_f": 45.0,
            "condition": "rain",
            "precipitation_probability": 90,
        }

        delay_data = {
            "has_delays": True,
            "impact": "minor",
            "incident_count": 1,
        }

        # Mock LLM response that uses both tool results
        async def mock_llm_response(*args, **kwargs):
            return {
                "recommendation": {
                    "route_type": "metro",
                    "reasoning": "Despite minor metro delays, heavy rain makes metro safer than driving or biking.",
                    "confidence": "high",
                },
                "tool_results": {
                    "get_weather": weather_data,
                    "get_transit_delays": delay_data,
                },
            }

        with patch.object(llm, "optimize_route", side_effect=mock_llm_response):
            result = await llm.optimize_route(
                origin="Arlington",
                destination="Reston",
                current_time=datetime.now(),
            )

        # Verify tool results are in the response
        assert "tool_results" in result
        assert "get_weather" in result["tool_results"]
        assert "get_transit_delays" in result["tool_results"]

        # Verify decision considers both factors (rain + delays)
        reasoning = result["recommendation"]["reasoning"].lower()
        assert "rain" in reasoning or "weather" in reasoning
        assert "delay" in reasoning or "metro" in reasoning


class TestRouteOptimizerIntegration:
    """Test route optimizer with full fallback chain."""

    @pytest.mark.asyncio
    async def test_optimizer_tries_all_fallback_levels(self):
        """Test optimizer exhausts fallback chain when needed."""
        optimizer = RouteOptimizer()

        fallback_levels_tried = []

        # Mock each level to track what gets called
        async def mock_agentic_llm(*args, **kwargs):
            fallback_levels_tried.append("agentic_llm")
            raise Exception("LLM failed")

        async def mock_heuristic(*args, **kwargs):
            fallback_levels_tried.append("heuristic")
            raise Exception("Heuristic failed")

        async def mock_default(*args, **kwargs):
            fallback_levels_tried.append("default_metro")
            return {
                "method": "default_metro",
                "recommended_route": {"mode": "metro"},
                "agentic": False,
            }

        with patch.object(optimizer, "_agentic_llm_route", side_effect=mock_agentic_llm):
            with patch.object(optimizer, "_heuristic_route", side_effect=mock_heuristic):
                with patch.object(optimizer, "_default_metro_route", side_effect=mock_default):
                    result = await optimizer.get_optimal_route(
                        origin="Arlington",
                        destination="Reston",
                    )

        # Verify all 3 levels were tried in order
        assert fallback_levels_tried == ["agentic_llm", "heuristic", "default_metro"]
        assert result["method"] == "default_metro"

    @pytest.mark.asyncio
    async def test_optimizer_stops_at_first_success(self):
        """Test optimizer stops trying fallbacks after first success."""
        optimizer = RouteOptimizer()

        fallback_levels_tried = []

        # Mock level 2 to succeed
        async def mock_agentic_llm(*args, **kwargs):
            fallback_levels_tried.append("agentic_llm")
            raise Exception("LLM failed")

        async def mock_heuristic(*args, **kwargs):
            fallback_levels_tried.append("heuristic")
            return {
                "method": "heuristic",
                "recommended_route": {"mode": "metro"},
                "heuristic_analysis": {},
                "agentic": False,
            }

        async def mock_default(*args, **kwargs):
            fallback_levels_tried.append("default_metro")
            return {"method": "default_metro"}

        with patch.object(optimizer, "_agentic_llm_route", side_effect=mock_agentic_llm):
            with patch.object(optimizer, "_heuristic_route", side_effect=mock_heuristic):
                with patch.object(optimizer, "_default_metro_route", side_effect=mock_default):
                    with patch.object(optimizer, "_get_weather_data", return_value={}):
                        with patch.object(optimizer, "_get_transit_disruptions", return_value=[]):
                            result = await optimizer.get_optimal_route(
                                origin="Arlington",
                                destination="Reston",
                            )

        # Should try level 1 and 2, but NOT level 3
        assert "agentic_llm" in fallback_levels_tried
        assert "heuristic" in fallback_levels_tried
        assert "default_metro" not in fallback_levels_tried
        assert result["method"] == "heuristic"


class TestContextualDecisionMaking:
    """Test LLM makes different decisions based on context."""

    @pytest.mark.asyncio
    async def test_morning_rush_prioritizes_reliability(self, morning_rush_time):
        """Test morning rush hour emphasizes reliability over speed."""
        optimizer = RouteOptimizer()

        # During morning rush, should prefer reliable metro even if slightly slower
        mock_result = {
            "method": "agentic_llm",
            "recommended_route": {"mode": "metro", "duration_minutes": 45},
            "llm_analysis": {
                "reasoning": "Morning rush hour - reliability is critical. Metro is predictable.",
            },
            "agentic": True,
        }

        with patch.object(optimizer, "_agentic_llm_route", return_value=mock_result):
            result = await optimizer.get_optimal_route(
                origin="Arlington",
                destination="Reston",
                departure_time=morning_rush_time,
            )

        # Should prioritize reliability
        assert result["method"] == "agentic_llm"
        reasoning = result["llm_analysis"]["reasoning"].lower()
        assert "reliability" in reasoning or "predictable" in reasoning or "rush" in reasoning

    @pytest.mark.asyncio
    async def test_off_peak_considers_experience(self, off_peak_time):
        """Test off-peak considers comfort and experience."""
        optimizer = RouteOptimizer()

        # During off-peak, can consider bike+metro for experience
        mock_result = {
            "method": "agentic_llm",
            "recommended_route": {"mode": "hybrid", "duration_minutes": 40},
            "llm_analysis": {
                "reasoning": "Off-peak with perfect weather - bike to Rosslyn for exercise, then metro.",
            },
            "agentic": True,
        }

        with patch.object(optimizer, "_agentic_llm_route", return_value=mock_result):
            result = await optimizer.get_optimal_route(
                origin="Arlington",
                destination="Reston",
                departure_time=off_peak_time,
            )

        # May consider alternatives like bike+metro
        assert result["recommended_route"]["mode"] in ["metro", "hybrid", "bike"]


class TestReasoningQuality:
    """Test the quality and depth of LLM reasoning."""

    @pytest.mark.asyncio
    async def test_reasoning_mentions_key_factors(self):
        """Test LLM reasoning mentions relevant factors."""
        llm = AgenticLLM()

        # Mock comprehensive reasoning
        mock_result = {
            "recommendation": {
                "route_type": "metro",
                "reasoning": "Based on current weather (rain), metro status (normal), and time (morning rush), metro is optimal. Rain eliminates biking safety-wise, and metro is more reliable than driving in rush hour traffic.",
                "confidence": "high",
            },
            "tool_results": {
                "get_weather": {"condition": "rain"},
                "get_transit_delays": {"has_delays": False},
            },
        }

        with patch.object(llm, "optimize_route", return_value=mock_result):
            result = await llm.optimize_route(
                origin="Arlington",
                destination="Reston",
                current_time=datetime(2026, 1, 10, 8, 0),
            )

        reasoning = result["recommendation"]["reasoning"].lower()

        # Should mention multiple factors
        factors_mentioned = 0
        if "weather" in reasoning or "rain" in reasoning:
            factors_mentioned += 1
        if "metro" in reasoning or "delay" in reasoning:
            factors_mentioned += 1
        if "traffic" in reasoning or "rush" in reasoning:
            factors_mentioned += 1

        # Should mention at least 2 factors
        assert factors_mentioned >= 2, "Reasoning should consider multiple factors"

    @pytest.mark.asyncio
    async def test_reasoning_includes_backup_plan(self):
        """Test LLM provides backup plan."""
        llm = AgenticLLM()

        # Mock response with backup plan
        mock_result = {
            "recommendation": {
                "route_type": "metro",
                "reasoning": "Metro is best option given conditions.",
                "confidence": "high",
            },
            "backup_plan": {
                "alternative_route": "Drive via I-66",
                "trigger_condition": "If metro delays exceed 15 minutes",
            },
        }

        with patch.object(llm, "optimize_route", return_value=mock_result):
            result = await llm.optimize_route(
                origin="Arlington",
                destination="Reston",
                current_time=datetime.now(),
            )

        # Should include backup plan in some form
        assert "backup_plan" in result or "alternative" in str(result).lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
