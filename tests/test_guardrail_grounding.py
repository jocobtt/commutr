"""Guardrails: free-text route types, and claims checked against the data the agent collected."""

import pytest

from src.services.guardrails import guardrails, normalise_route_type

NORMAL = {"get_trip_metro_status": {"status": "normal"}}
DELAYS = {"get_trip_metro_status": {"status": "delays"}}
EMPTY = {"get_trip_metro_status": {"status": "no_predictions"}}
DRY = {"get_weather": {"condition": "clear", "precipitation_probability": 5}}
WET = {"get_weather": {"condition": "rain", "precipitation_probability": 80}}


def rec(route="drive", reasoning="", **kw):
    return {"route_type": route, "reasoning": reasoning, **kw}


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("hybrid (Metro preferred, Drive recommended)", "hybrid"),
        ("Bike + Metro", "bike_metro"),
        ("bike-metro", "bike_metro"),
        ("metro or drive", "metro"),
        ("  Drive ", "drive"),
        ("teleport", None),
        ("ride_share", None),
        ("", None),
        (None, None),
        (5, None),
    ],
)
def test_normalise_route_type(raw, expected):
    assert normalise_route_type(raw) == expected


def test_free_text_route_type_is_used_and_recorded():
    r = guardrails.validate(rec("hybrid (Metro preferred, Drive recommended)"), {})
    assert r.safe_route_type == "hybrid"
    assert r.original_route_type == "hybrid (Metro preferred, Drive recommended)"
    assert any("normalised" in v for v in r.violations)


def test_weather_safety_applies_to_the_normalised_type():
    r = guardrails.validate(rec("bike (weather permitting)"), WET)
    assert r.safe_route_type == "metro"


def test_unknown_free_text_is_still_invalid():
    r = guardrails.validate(rec("teleport (fast)"), {})
    assert r.safe_route_type == "metro" and not r.passed


def test_false_metro_outage_reverts_a_non_metro_decision():
    r = guardrails.validate(rec("drive", "The Silver Line is delayed, so driving is best."), NORMAL)
    assert r.safe_route_type == "metro"
    assert any("contradicted" in c for c in r.ungrounded_claims)
    assert any("reverting to metro" in v for v in r.violations)


def test_real_outage_keeps_the_decision():
    r = guardrails.validate(rec("drive", "The Silver Line is delayed."), DELAYS)
    assert r.safe_route_type == "drive" and r.ungrounded_claims == []


def test_empty_prediction_feed_does_not_support_an_outage_claim():
    r = guardrails.validate(rec("drive", "No scheduled trains are running."), EMPTY)
    assert r.safe_route_type == "drive"  # flagged, not reverted: absence of data isn't proof
    assert any("not supported" in c for c in r.ungrounded_claims)


def test_outage_claim_without_a_status_tool_is_unverified():
    r = guardrails.validate(rec("drive", "Metro trains are suspended."), {})
    assert r.safe_route_type == "drive"
    assert any("no status tool" in c for c in r.ungrounded_claims)


@pytest.mark.parametrize(
    "text",
    [
        "No delays on the Silver Line right now.",
        "Metro is running without disruption.",
        "The metro is not delayed.",
    ],
)
def test_negated_statements_are_not_claims(text):
    r = guardrails.validate(rec("metro", text), NORMAL)
    assert r.ungrounded_claims == []


def test_rain_claim_against_dry_weather_is_flagged():
    r = guardrails.validate(rec("metro", "It is raining so avoid biking."), DRY)
    assert any("contradicted" in c for c in r.ungrounded_claims)
    assert r.safe_route_type == "metro"


def test_rain_claim_with_wet_weather_is_fine():
    r = guardrails.validate(rec("metro", "Rain is expected, so metro."), WET)
    assert r.ungrounded_claims == []


def test_rain_claim_without_weather_check_is_flagged():
    r = guardrails.validate(rec("metro", "Heavy rain expected."), {})
    assert any("not checked" in c for c in r.ungrounded_claims)


def test_junk_reasoning_never_raises():
    for bad in (None, 5, ["x"], {"a": 1}):
        guardrails.validate(
            {"route_type": "metro", "reasoning": bad, "specific_route": bad}, NORMAL
        )
    guardrails.validate(
        rec("metro", "delayed"), {"get_trip_metro_status": "oops", "get_weather": []}
    )


@pytest.mark.parametrize(
    "est,computed,flagged",
    [
        (25, 15, False),
        (30, 15, False),
        (90, 15, True),
        (5, 60, True),
        (None, 15, False),
        (20, None, False),
    ],
)
def test_duration_against_computed_route(est, computed, flagged):
    out = guardrails.check_duration_against_route({"estimated_time_minutes": est}, computed)
    assert bool(out) is flagged
