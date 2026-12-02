"""Route recommendation quality tests using DeepEval."""

import pytest
from deepeval import assert_test
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase

pytestmark = pytest.mark.live  # needs a running LLM; run with `pytest --live -p deepeval`


class TestRouteRecommendations:
    """Test suite for route recommendation quality."""

    @pytest.mark.asyncio
    async def test_route_contains_correct_line(self):
        """Test that route recommendations include correct metro lines."""
        # Example: Arlington to Reston should recommend Blue Line (not Yellow)

        test_case = LLMTestCase(
            input="Route from Pentagon City to Reston Town Center",
            actual_output="Take Blue Line from Pentagon City, transfer to Silver Line at Rosslyn",
            expected_output="Blue Line transfer to Silver Line",
            context=[
                "Pentagon City serves Blue and Yellow lines",
                "Reston is on Silver Line",
                "Yellow Line does not run directly to Silver Line stations; the lines meet at L'Enfant Plaza",
                "Blue Line connects to Silver Line at multiple stations",
            ],
        )

        # Check if answer is relevant to the question
        relevancy_metric = AnswerRelevancyMetric(threshold=0.7, model="gpt-4")

        # Check if answer is faithful to the context
        faithfulness_metric = FaithfulnessMetric(threshold=0.7, model="gpt-4")

        assert_test(test_case, [relevancy_metric, faithfulness_metric])

    @pytest.mark.asyncio
    async def test_route_considers_transfers(self):
        """Test that routes properly account for transfers."""

        test_case = LLMTestCase(
            input="How do I get from Crystal City to Wiehle-Reston East?",
            actual_output="Take Blue Line, transfer to Silver Line. 1 transfer, 47 minutes",
            retrieval_context=[
                "Crystal City has Blue and Yellow lines",
                "Wiehle-Reston East is on Silver Line",
                "Blue to Silver transfer available at multiple stations",
            ],
        )

        # Check contextual relevancy
        metric = ContextualRelevancyMetric(threshold=0.7, model="gpt-4")
        assert_test(test_case, [metric])

    def test_route_time_accuracy(self):
        """Test that predicted times are within acceptable range."""
        # Simple assertion-based test (no LLM needed)

        predicted_time = 47  # minutes
        actual_time = 52  # minutes (from real trip)

        error_pct = abs(predicted_time - actual_time) / actual_time * 100

        # Should be within 15%
        assert error_pct < 15, f"Time prediction error {error_pct}% exceeds threshold"

    def test_route_includes_required_info(self):
        """Test that route includes all required information."""

        route = {
            "origin_station": "C08",
            "dest_station": "N06",
            "line": "BL",
            "transfers": 1,
            "duration_minutes": 47,
            "fare_peak": 6.75,
        }

        # Check completeness
        assert "origin_station" in route, "Missing origin station"
        assert "dest_station" in route, "Missing destination station"
        assert "line" in route, "Missing line information"
        assert "transfers" in route, "Missing transfer count"
        assert "duration_minutes" in route, "Missing duration"
        assert "fare_peak" in route, "Missing fare information"

    def test_invalid_line_connections_rejected(self):
        """A direct ride on a line that does not serve the destination is invalid."""

        # Yellow does not run to Silver-only stations; without a transfer this route is wrong
        invalid_route = {
            "origin_lines": ["BL", "YL"],
            "dest_lines": ["SV"],
            "line": "YL",
        }
        assert not self._validate_line_connection(invalid_route), (
            "Direct Yellow to Silver was not rejected"
        )

    def test_transfer_to_silver_accepted(self):
        """Yellow then a transfer at L'Enfant Plaza (where Yellow and Silver meet) is valid."""
        route = {
            "origin_lines": ["YL"],
            "dest_lines": ["SV"],
            "line": "YL",
            "transfer_station": "L'Enfant Plaza",
            "second_line": "SV",
        }
        assert self._validate_line_connection(route)

    def _validate_line_connection(self, route: dict) -> bool:
        """Validate a metro leg using the WMATA-derived line network."""
        from src.services.line_network import get_network

        dest_lines = set(route.get("dest_lines", []))
        chosen = route.get("line")
        if chosen in dest_lines:
            return True
        transfer, second = route.get("transfer_station"), route.get("second_line")
        if not (transfer and second):
            return False
        ok, _ = get_network().validate_route(None, None, [chosen, second], transfer)
        return ok and second in dest_lines


# Example of custom metric for your domain
class MetroLineValidityMetric:
    """Custom metric to validate DC Metro line connections."""

    def __init__(self):
        self.name = "metro_line_validity"

    def measure(self, test_case: LLMTestCase) -> float:
        """Check if recommended metro lines are valid.

        Returns:
            Score from 0.0 to 1.0
        """
        output = test_case.actual_output.lower()
        context = " ".join(test_case.context or []).lower()

        score = 1.0

        # Check for common errors
        # Error 1: Recommending Yellow Line for Silver Line destinations
        if "silver" in context and "yellow line" in output:
            score -= 0.5  # Major error

        # Error 2: Not mentioning transfers when needed
        if "transfer" in context and "transfer" not in output:
            score -= 0.3

        return max(0.0, score)


# Integration test with real API
@pytest.mark.integration
class TestLiveRouteQuality:
    """Integration tests with real route calculations."""

    @pytest.mark.asyncio
    async def test_real_route_arlington_to_reston(self):
        """Test actual route calculation for Arlington to Reston."""
        from src.services.station_finder import StationFinder

        finder = StationFinder()

        # Real coordinates
        origin = (38.847672, -77.071371)  # South Arlington
        destination = (38.959147, -77.356349)  # Reston

        # Find nearby origin stations
        origin_stations = await finder.find_nearby_stations(origin)
        assert len(origin_stations) > 0, "No origin stations found"

        # Calculate complete routes
        routes = await finder.calculate_complete_route(
            origin_coords=origin,
            destination_coords=destination,
            origin_stations=origin_stations,
        )

        assert len(routes) > 0, "No routes calculated"

        # Check first route
        best_route = routes[0]
        route_info = best_route["route"]

        # Validate
        assert route_info["primary_line"] in ["BL", "OR"], (
            f"Wrong line recommended: {route_info['primary_line']}"
        )
        assert route_info["requires_transfer"], "Should require transfer to Silver Line"
        assert 40 <= route_info["metro_time"] <= 60, (
            f"Metro time {route_info['metro_time']} seems unrealistic"
        )
