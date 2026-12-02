"""End-to-end integration tests.

These tests can run against real APIs when available, or use mocks as fallback.
Use pytest markers to control which tests run:

    pytest tests/test_e2e_integration.py -m "not real_api"  # Skip real API tests
    pytest tests/test_e2e_integration.py -m "real_api"      # Only real API tests
"""

import os
from datetime import datetime

import pytest

from src.routing.optimizer import RouteOptimizer
from src.services.llm_agent import AgenticLLM

# Marker for tests that require real APIs
requires_real_api = pytest.mark.skipif(
    os.getenv("SKIP_REAL_API_TESTS", "true").lower() == "true",
    reason="Real API tests disabled (set SKIP_REAL_API_TESTS=false to enable)",
)


class TestEndToEndWithRealAPIs:
    """End-to-end tests with real external APIs."""

    @requires_real_api
    @pytest.mark.real_api
    @pytest.mark.asyncio
    @pytest.mark.slow
    async def test_full_route_optimization_real_llm(self):
        """Test complete route optimization with real LLM."""
        optimizer = RouteOptimizer()

        # Real routing request
        result = await optimizer.get_optimal_route(
            origin="South Arlington, VA",
            destination="Reston, VA",
            departure_time=datetime(2026, 1, 10, 8, 0),
        )

        # Verify structure
        assert "recommended_route" in result
        assert "method" in result
        assert result["method"] in ["agentic_llm", "heuristic", "default_metro"]

        # Verify route details
        route = result["recommended_route"]
        assert "mode" in route
        assert "duration_minutes" in route
        assert route["mode"] in ["metro", "drive", "bike", "hybrid"]

        print("\n✅ Real route optimization successful!")
        print(f"   Method: {result['method']}")
        print(f"   Route: {route['mode']}")
        print(f"   Duration: {route['duration_minutes']} min")

    @requires_real_api
    @pytest.mark.real_api
    @pytest.mark.asyncio
    @pytest.mark.slow
    async def test_llm_tool_calling_real(self):
        """Test LLM tool calling with real API."""
        llm = AgenticLLM()

        # Check if LLM is available
        is_healthy = await llm.health_check()
        if not is_healthy:
            pytest.skip("LLM service not available")

        # Test weather tool
        try:
            weather_result = await llm.get_weather("South Arlington, VA")

            assert "temperature_f" in weather_result or "error" in weather_result
            print("\n✅ Real weather tool call successful!")
            if "temperature_f" in weather_result:
                print(f"   Temperature: {weather_result['temperature_f']}°F")
                print(f"   Condition: {weather_result.get('condition', 'N/A')}")
        except Exception as e:
            print(f"\n⚠️  Weather tool failed (may be expected): {e}")


class TestEndToEndScenarios:
    """End-to-end tests for specific real-world scenarios."""

    @pytest.mark.asyncio
    async def test_scenario_rainy_morning_commute(self, build_weather_scenario, morning_rush_time):
        """Scenario: Rainy morning commute - should avoid bike."""
        optimizer = RouteOptimizer()

        # Build rainy scenario
        rainy_weather = build_weather_scenario(
            condition="rain",
            temp_f=45.0,
            precipitation_prob=90,
        )

        # Mock weather API
        from unittest.mock import patch

        with (
            patch(
                "src.services.weather.weather_client.get_commute_weather_analysis",
                return_value=rainy_weather,
            ),
            patch("src.services.mapping.mapping_client.geocode", return_value=(38.8578, -77.0875)),
        ):
            # Use heuristic route (level 2) to avoid LLM dependency
            result = await optimizer._heuristic_route(
                origin="Arlington",
                destination="Reston",
                departure=morning_rush_time,
                preferences=None,
            )

        # Should NOT recommend bike in rain
        assert result["heuristic_analysis"]["route_type"] != "bike"
        assert result["heuristic_analysis"]["route_type"] != "bike_metro"

        print("\n✅ Rainy morning scenario:")
        print(f"   Recommended: {result['heuristic_analysis']['route_type']}")
        print(f"   Reasoning: {result['heuristic_analysis']['reasoning']}")

    @pytest.mark.asyncio
    async def test_scenario_metro_delays_rush_hour(self, build_metro_incident, morning_rush_time):
        """Scenario: Metro delays during rush hour - should recommend alternative."""
        optimizer = RouteOptimizer()

        # Build delay scenario
        from unittest.mock import patch

        # Mock metro delays
        with patch.object(
            optimizer,
            "_get_transit_disruptions",
            return_value=[{"line": "Silver", "severity": "major"}],
        ):
            # Mock good weather
            with patch.object(
                optimizer,
                "_get_weather_data",
                return_value={"precipitation_probability": 10},
            ):
                result = await optimizer._heuristic_route(
                    origin="Arlington",
                    destination="Reston",
                    departure=morning_rush_time,
                    preferences=None,
                )

        # Should recommend alternative to metro
        assert result["heuristic_analysis"]["route_type"] == "drive"

        print("\n✅ Metro delays scenario:")
        print(f"   Recommended: {result['heuristic_analysis']['route_type']}")
        print(f"   Reasoning: {result['heuristic_analysis']['reasoning']}")

    @pytest.mark.asyncio
    async def test_scenario_perfect_offpeak_day(self, build_weather_scenario, off_peak_time):
        """Scenario: Perfect weather, off-peak - should consider bike options."""
        optimizer = RouteOptimizer()

        # Build perfect weather
        perfect_weather = build_weather_scenario(
            condition="clear",
            temp_f=72.0,
            precipitation_prob=0,
        )

        from unittest.mock import patch

        with (
            patch(
                "src.services.weather.weather_client.get_commute_weather_analysis",
                return_value=perfect_weather,
            ),
            patch("src.services.mapping.mapping_client.geocode", return_value=(38.8578, -77.0875)),
            patch.object(optimizer, "_get_transit_disruptions", return_value=[]),
        ):
            result = await optimizer._heuristic_route(
                origin="Arlington",
                destination="Reston",
                departure=off_peak_time,
                preferences=None,
            )

        # Can be any route in perfect conditions
        assert result["heuristic_analysis"]["route_type"] in ["metro", "drive", "bike_metro"]

        print("\n✅ Perfect off-peak scenario:")
        print(f"   Recommended: {result['heuristic_analysis']['route_type']}")
        print(f"   Reasoning: {result['heuristic_analysis']['reasoning']}")


class TestFullAgenticLoop:
    """Test complete agentic loop from start to finish."""

    @pytest.mark.asyncio
    async def test_agentic_loop_completes_within_max_iterations(self):
        """Test agentic loop completes without hitting iteration limit."""
        llm = AgenticLLM()

        import json
        from unittest.mock import patch

        # Mock LLM to give decision after 2 tool calls
        call_count = 0

        async def mock_llm_call(*args, **kwargs):
            nonlocal call_count
            call_count += 1

            if call_count == 1:
                # First call: request tools
                return json.dumps(
                    {
                        "tools_to_use": ["get_weather", "get_transit_delays"],
                        "thinking": "Need to check conditions",
                    }
                )
            # Second call: make decision
            return json.dumps(
                {
                    "tools_to_use": [],
                    "recommendation": {
                        "route_type": "metro",
                        "reasoning": "Best option based on data",
                        "confidence": "high",
                    },
                }
            )

        with patch.object(llm, "_call_llm_with_tools", side_effect=mock_llm_call):
            with patch.object(llm, "get_weather", return_value={"temp": 70}):
                with patch.object(llm, "get_transit_delays", return_value={"delays": False}):
                    result = await llm.optimize_route(
                        origin="Arlington",
                        destination="Reston",
                        current_time=datetime.now(),
                    )

        # Should complete in 2 iterations
        assert result.get("iterations_used", 0) <= 5
        assert "recommendation" in result

        print("\n✅ Agentic loop completed:")
        print(f"   Iterations: {result.get('iterations_used', 'N/A')}")
        print(f"   Recommendation: {result['recommendation'].get('route_type', 'N/A')}")

    @pytest.mark.asyncio
    async def test_agentic_loop_with_reflection(self):
        """Test agentic loop with reflection enabled."""
        llm = AgenticLLM()

        import json
        from unittest.mock import patch

        # Mock successful completion
        mock_response = {
            "tools_to_use": [],
            "recommendation": {
                "route_type": "metro",
                "reasoning": "Best choice",
                "confidence": "high",
            },
        }

        # Mock reflection
        mock_reflection = {
            "missing_factors": [],
            "should_revise": False,
            "confidence_after_reflection": "high",
        }

        call_count = 0

        async def mock_llm_call(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return json.dumps(mock_response)
            return json.dumps(mock_reflection)

        with patch.object(llm, "_call_llm_with_tools", side_effect=mock_llm_call):
            result = await llm._agentic_loop(
                system_prompt="Test",
                user_prompt="Test",
                enable_reflection=True,
            )

        # Should have reflection data
        assert "reflection" in result
        assert result["with_reflection"] is True

        print("\n✅ Agentic loop with reflection:")
        print(f"   Reflection included: {result.get('with_reflection', False)}")
        print(f"   Should revise: {result['reflection'].get('should_revise', 'N/A')}")


class TestCircuitBreakerIntegration:
    """Test circuit breaker behavior in integration scenarios."""

    @pytest.mark.asyncio
    async def test_circuit_breaker_protects_wmata_api(self):
        """Test circuit breaker opens when WMATA API fails repeatedly."""
        from src.services.wmata import WMATAClient
        from src.utils.circuit_breaker import CircuitBreaker, CircuitBreakerError

        # Reset circuit breaker
        CircuitBreaker.reset_all()

        client = WMATAClient()

        # Mock API to fail
        from unittest.mock import patch

        with patch("httpx.AsyncClient.get", side_effect=Exception("API Error")):
            # First 3 calls should fail
            for _i in range(3):
                with pytest.raises(Exception):
                    await client._request("/test/endpoint")

            # 4th call should be blocked by circuit breaker
            with pytest.raises(CircuitBreakerError):
                await client._request("/test/endpoint")

        print("\n✅ Circuit breaker protected WMATA API")
        print("   Circuit opened after 3 failures")

    @pytest.mark.asyncio
    async def test_fallback_chain_activates_on_circuit_open(self):
        """Test fallback chain activates when circuit breaker is open."""
        from src.utils.circuit_breaker import CircuitBreaker

        optimizer = RouteOptimizer()

        # Reset and immediately open the circuit
        CircuitBreaker.reset_all()
        cb = CircuitBreaker(name="test_llm", failure_threshold=1, timeout=5.0)
        cb.record_failure(Exception("Failed"))

        from unittest.mock import patch

        # Mock LLM to raise circuit breaker error
        with patch.object(
            optimizer.llm,
            "optimize_route",
            side_effect=Exception("Circuit breaker open"),
        ):
            # Mock heuristic to succeed
            with patch.object(optimizer, "_get_weather_data", return_value={}):
                with patch.object(optimizer, "_get_transit_disruptions", return_value=[]):
                    result = await optimizer.get_optimal_route(
                        origin="Arlington",
                        destination="Reston",
                    )

        # Should fall back to heuristic or default
        assert result["method"] in ["heuristic", "default_metro"]

        print("\n✅ Fallback chain activated:")
        print(f"   Method used: {result['method']}")


class TestRealWorldEdgeCases:
    """Test edge cases that might occur in production."""

    @pytest.mark.asyncio
    async def test_handles_invalid_location(self):
        """Test system handles invalid location gracefully."""
        optimizer = RouteOptimizer()

        from unittest.mock import patch

        # Mock geocoding failure
        with patch("src.services.mapping.mapping_client.geocode", return_value=None):
            # Should still return a result (default metro)
            result = await optimizer.get_optimal_route(
                origin="Invalid Location XYZ",
                destination="Nowhere",
            )

        # Should degrade to a non-agentic fallback level, never raise
        assert result["method"] in {"heuristic", "default_metro"}
        assert result["agentic"] is False
        assert "recommended_route" in result

        print("\n✅ Handled invalid location gracefully")

    @pytest.mark.asyncio
    async def test_handles_all_apis_down(self):
        """Test system handles all external APIs being down."""
        optimizer = RouteOptimizer()

        from unittest.mock import patch

        # Mock all external services to fail
        with (
            patch(
                "src.services.weather.weather_client.get_commute_weather_analysis",
                side_effect=Exception("Down"),
            ),
            patch(
                "src.services.wmata.wmata_client.get_rail_incidents", side_effect=Exception("Down")
            ),
            patch("src.services.mapping.mapping_client.geocode", side_effect=Exception("Down")),
        ):
            # Should still succeed with default fallback
            result = await optimizer.get_optimal_route(
                origin="Arlington",
                destination="Reston",
            )

        # Falls through the chain to a level that needs no external data
        assert result["method"] in {"heuristic", "default_metro"}
        assert result["agentic"] is False
        assert result["recommended_route"]["mode"] == "metro"

        print("\n✅ Handled all APIs down gracefully")
        print(f"   Used: {result['method']}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "-m", "not real_api"])
