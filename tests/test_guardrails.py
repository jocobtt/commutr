"""Tests for RecommendationGuardrails."""

import pytest

from src.services.guardrails import (
    MAX_REALISTIC_DURATION,
    MIN_REALISTIC_DURATION,
    RecommendationGuardrails,
    guardrails,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def rec(route_type="metro", duration=None):
    """Build a minimal recommendation dict."""
    r = {"route_type": route_type, "reasoning": "test", "confidence": "high"}
    if duration is not None:
        r["predicted_duration_minutes"] = duration
    return r


def weather(condition="clear", precip=10):
    """Build a minimal tool_results dict with weather data."""
    return {"get_weather": {"condition": condition, "precipitation_probability": precip}}


# ---------------------------------------------------------------------------
# Tests: module-level singleton
# ---------------------------------------------------------------------------


def test_singleton_is_instance():
    assert isinstance(guardrails, RecommendationGuardrails)


# ---------------------------------------------------------------------------
# Tests: valid recommendation passes
# ---------------------------------------------------------------------------


def test_valid_recommendation_passes():
    result = guardrails.validate(rec("metro", duration=45), weather())
    assert result.passed is True
    assert result.violations == []
    assert result.safe_route_type == "metro"


def test_valid_drive_passes():
    result = guardrails.validate(rec("drive", duration=30), weather())
    assert result.passed is True
    assert result.safe_route_type == "drive"


# ---------------------------------------------------------------------------
# Tests: invalid route type
# ---------------------------------------------------------------------------


def test_invalid_route_type_flagged():
    result = guardrails.validate(rec("flying_car"), {})
    assert result.passed is False
    assert any("flying_car" in v for v in result.violations)
    assert result.safe_route_type == "metro"


def test_empty_route_type_flagged():
    result = guardrails.validate(rec(""), {})
    assert result.passed is False
    assert result.safe_route_type == "metro"


# ---------------------------------------------------------------------------
# Tests: duration sanity checks (violations flagged but route_type kept)
# ---------------------------------------------------------------------------


def test_duration_too_high_flagged():
    result = guardrails.validate(rec("metro", duration=MAX_REALISTIC_DURATION + 1), {})
    assert result.passed is False
    assert any("Unrealistic duration" in v for v in result.violations)
    # Route type itself is valid — should NOT fall back
    assert result.safe_route_type == "metro"


def test_duration_too_low_flagged():
    result = guardrails.validate(rec("drive", duration=MIN_REALISTIC_DURATION - 1), {})
    assert result.passed is False
    assert result.safe_route_type == "drive"


def test_duration_at_max_ok():
    result = guardrails.validate(rec("metro", duration=MAX_REALISTIC_DURATION), {})
    assert result.passed is True


def test_duration_at_min_ok():
    result = guardrails.validate(rec("walk", duration=MIN_REALISTIC_DURATION), {})
    assert result.passed is True


def test_non_numeric_duration_flagged():
    bad = {"route_type": "metro", "predicted_duration_minutes": "fast"}
    result = guardrails.validate(bad, {})
    assert result.passed is False


def test_missing_duration_ok():
    result = guardrails.validate(rec("metro"), {})
    assert result.passed is True


# ---------------------------------------------------------------------------
# Tests: weather safety checks
# ---------------------------------------------------------------------------


def test_bike_in_storm_flagged():
    result = guardrails.validate(rec("bike"), weather("storm", precip=90))
    assert result.passed is False
    assert any("storm" in v.lower() for v in result.violations)
    assert result.safe_route_type == "metro"


def test_bike_metro_in_storm_flagged():
    result = guardrails.validate(rec("bike_metro"), weather("storm"))
    assert result.passed is False
    assert result.safe_route_type == "metro"


def test_walk_in_storm_flagged():
    result = guardrails.validate(rec("walk"), weather("storm"))
    assert result.passed is False
    assert result.safe_route_type == "metro"


def test_bike_in_snow_flagged():
    result = guardrails.validate(rec("bike"), weather("snow"))
    assert result.passed is False
    assert result.safe_route_type == "metro"


def test_walk_in_snow_ok():
    """Walk is allowed in snow (only biking is blocked for snow)."""
    result = guardrails.validate(rec("walk"), weather("snow"))
    assert result.passed is True
    assert result.safe_route_type == "walk"


def test_bike_in_heavy_rain_flagged():
    result = guardrails.validate(rec("bike"), weather("clear", precip=80))
    assert result.passed is False
    assert result.safe_route_type == "metro"


def test_bike_in_light_rain_ok():
    result = guardrails.validate(rec("bike"), weather("clear", precip=40))
    assert result.passed is True
    assert result.safe_route_type == "bike"


def test_drive_in_storm_ok():
    """Driving is always safe regardless of weather condition."""
    result = guardrails.validate(rec("drive"), weather("storm"))
    assert result.passed is True
    assert result.safe_route_type == "drive"


def test_metro_always_safe_any_weather():
    for condition in ("storm", "snow", "rain", "fog", "clear"):
        result = guardrails.validate(rec("metro"), weather(condition, precip=100))
        assert result.passed is True, f"Expected metro safe in {condition}"
        assert result.safe_route_type == "metro"


def test_no_weather_data_ok():
    """Fails open: no weather data → no weather violation."""
    result = guardrails.validate(rec("bike"), {})
    assert result.passed is True
    assert result.safe_route_type == "bike"


def test_empty_weather_dict_ok():
    result = guardrails.validate(rec("bike"), {"get_weather": {}})
    assert result.passed is True


# ---------------------------------------------------------------------------
# Tests: combined violations
# ---------------------------------------------------------------------------


def test_invalid_type_and_bad_duration_both_flagged():
    bad = {"route_type": "teleport", "predicted_duration_minutes": 1}
    result = guardrails.validate(bad, {})
    assert result.passed is False
    assert len(result.violations) == 2
    assert result.safe_route_type == "metro"


def test_valid_type_bad_duration_only_keeps_route_type():
    """Duration violation alone should NOT trigger fallback to metro."""
    result = guardrails.validate(rec("drive", duration=400), {})
    assert result.passed is False
    assert result.safe_route_type == "drive"  # duration-only → keep type


# ---------------------------------------------------------------------------
# Tests: pytest parametrize for all valid route types
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "route_type",
    ["metro", "drive", "bike", "hybrid", "bike_metro", "walk"],
)
def test_all_valid_route_types_pass_no_weather(route_type):
    result = guardrails.validate(rec(route_type), {})
    assert result.passed is True
    assert result.safe_route_type == route_type
