"""The LLM's metro claims are reconciled with the route the user is actually shown."""

from datetime import datetime
from unittest.mock import AsyncMock

import pytest

from src.routing.optimizer import RouteOptimizer
from src.services.guardrails import guardrails
from src.services.line_network import describe_plan

PLAN = {
    "board_station": "Vienna/Fairfax-GMU",
    "alight_station": "Reston Town Center",
    "lines": ["OR", "SV"],
    "transfer_station": "East Falls Church",
}


def test_describe_plan_with_transfer_and_direct():
    assert describe_plan(PLAN) == (
        "Orange Line from Vienna/Fairfax-GMU to East Falls Church, then Silver Line to "
        "Reston Town Center (change at East Falls Church)"
    )
    direct = {
        "board_station": "A",
        "alight_station": "B",
        "lines": ["BL"],
        "transfer_station": None,
    }
    assert describe_plan(direct) == "Blue Line from A to B"


@pytest.mark.parametrize(
    "rec,differs",
    [
        ({}, False),  # nothing named, nothing to contradict
        ({"lines": ["OR", "SV"], "transfer_station": "East Falls Church"}, False),
        ({"board_station": "Vienna", "alight_station": "reston town center"}, False),  # aliases
        ({"lines": ["SV"]}, True),
        ({"lines": ["OR", "SV"], "transfer_station": "Rosslyn"}, True),
        ({"board_station": "Ballston-MU"}, True),
        ({"lines": "SV", "board_station": 5}, False),  # junk types are ignored, never raise
    ],
)
def test_reconcile_metro_plan(rec, differs):
    out = guardrails.reconcile_metro_plan(rec, PLAN)
    assert bool(out) is differs
    if out:
        assert out.startswith("Metro plan replaced")


def test_apply_metro_plan_overwrites_and_keeps_the_original():
    rec = {
        "route_type": "metro",
        "lines": ["SV"],
        "board_station": "Vienna",
        "specific_route": "Take Silver",
    }
    out = RouteOptimizer._apply_metro_plan(rec, PLAN)
    assert out["lines"] == ["OR", "SV"] and out["transfer_station"] == "East Falls Church"
    assert out["metro_plan_source"] == "computed"
    assert out["llm_original_metro"] == {
        "lines": ["SV"],
        "board_station": "Vienna",
        "specific_route": "Take Silver",
    }
    assert rec["lines"] == ["SV"]  # input untouched


def test_apply_metro_plan_when_llm_said_nothing_adds_no_original():
    out = RouteOptimizer._apply_metro_plan({"route_type": "metro", "lines": []}, PLAN)
    assert "llm_original_metro" not in out and out["lines"] == ["OR", "SV"]


class _LLM:
    def __init__(self, rec):
        self._rec = rec

    async def optimize_route(self, **kw):
        return {"recommendation": self._rec, "tool_results": {}}


async def _run(rec, route_details):
    opt = RouteOptimizer()
    opt.llm = _LLM(rec)
    opt._get_route_details = AsyncMock(return_value=route_details)
    return await opt._agentic_llm_route("a", "b", datetime(2026, 11, 16, 8, 0))


@pytest.mark.asyncio
async def test_wrong_llm_lines_are_replaced_in_the_response():
    rec = {
        "route_type": "metro",
        "board_station": "Vienna/Fairfax-GMU",
        "alight_station": "Reston Town Center",
        "lines": ["SV"],  # invalid: Silver does not serve Vienna
        "specific_route": "Take the Silver Line straight there",
    }
    out = await _run(rec, {"id": "metro_live", "duration_minutes": 63, "metro_plan": PLAN})
    shown = out["llm_analysis"]["recommendation"]
    assert shown["lines"] == ["OR", "SV"]
    assert shown["transfer_station"] == "East Falls Church"
    assert "Silver Line straight" not in shown["specific_route"]
    assert shown["llm_original_metro"]["lines"] == ["SV"]
    g = out["guardrails"]
    assert g["corrected_metro"] == PLAN and g["passed"] is False
    assert any(v.startswith("Invalid metro lines") for v in g["violations"])
    assert any(v.startswith("Metro plan replaced") for v in g["violations"])


@pytest.mark.asyncio
async def test_agreeing_llm_is_untouched_and_passes():
    rec = {"route_type": "metro", "lines": ["OR", "SV"], "transfer_station": "East Falls Church"}
    out = await _run(rec, {"id": "metro_live", "duration_minutes": 63, "metro_plan": PLAN})
    assert out["guardrails"]["passed"] is True
    assert "llm_original_metro" not in out["llm_analysis"]["recommendation"]


@pytest.mark.asyncio
async def test_non_metro_route_has_no_plan_to_apply():
    rec = {"route_type": "drive", "reasoning": "light traffic"}
    out = await _run(rec, {"id": "drive_live", "duration_minutes": 20})
    assert out["guardrails"]["corrected_metro"] is None
    assert out["llm_analysis"]["recommendation"] == rec
