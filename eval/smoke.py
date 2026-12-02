"""Offline regression gate: no LLM, no network, no API keys.

Checks the deterministic safety net around the LLM, which is what must hold no matter
what the model says:

  1. guardrails      - invariants over a grid of (route type x weather x precip x duration),
                       judged by an independent oracle written here, not copied from the code
  2. heuristic       - the rule-based router's decision table (weather x disruptions)
  3. fallback chain  - agentic -> heuristic -> default metro, including junk LLM output
  4. fixtures        - tests/fixtures/route_test_cases.json is well-formed

Every floor is 100%: these are deterministic rules, so any miss is a real regression.
Anything that needs a model lives in the LLM evals, not here.

Usage (from repo root):
    uv run python eval/smoke.py            # exit 1 on any failure
    uv run python eval/smoke.py --write    # also write eval/SMOKE_RESULTS.md
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import metro_graph as MG

from src.routing.optimizer import RouteOptimizer
from src.services.guardrails import guardrails

# --- independent oracle -------------------------------------------------------------------
VALID = {"metro", "drive", "bike", "hybrid", "bike_metro", "walk"}
STORM_UNSAFE = {"bike", "bike_metro", "walk"}
WET_UNSAFE = {"bike", "bike_metro"}


def oracle_safe_type(route_type, condition, precip) -> str:
    """What the route type must be after guardrails, per the documented policy."""
    if not isinstance(route_type, str) or route_type not in VALID:
        return "metro"
    cond = str(condition).lower()
    try:
        p = int(precip)
    except (TypeError, ValueError):
        p = 0
    if cond == "storm":
        unsafe = STORM_UNSAFE
    elif cond in ("snow", "rain") or p > 70:
        unsafe = WET_UNSAFE
    else:
        unsafe = set()
    return "metro" if route_type in unsafe else route_type


class Check:
    def __init__(self, name: str):
        self.name, self.total, self.failures = name, 0, []

    def expect(self, ok: bool, detail: str) -> None:
        self.total += 1
        if not ok:
            self.failures.append(detail)

    @property
    def passed(self) -> int:
        return self.total - len(self.failures)


# --- 1. guardrails ------------------------------------------------------------------------
ROUTE_TYPES = [*sorted(VALID), "teleport", "", "METRO", None, 42]
CONDITIONS = ["clear", "rain", "snow", "storm", "Storm", "unknown", "", None]
PRECIPS = [0, 50, 70, 71, 100, "high", None]
DURATIONS = [None, 3, 5, 45, 300, 301, "abc"]
JUNK_ROUTE_TYPES = [["metro"], {"a": 1}]  # unhashable: JSON can produce these


def check_guardrails() -> list[Check]:
    safe_type = Check("guardrails: safe route type matches policy")
    keeps_valid = Check("guardrails: never returns an invalid route type")
    flags = Check("guardrails: flags every invalid/unsafe/odd-duration case")
    no_crash = Check("guardrails: never raises on junk input")

    for rt, cond, precip, dur in itertools.product(ROUTE_TYPES, CONDITIONS, PRECIPS, DURATIONS):
        rec = {"route_type": rt}
        if dur is not None:
            rec["predicted_duration_minutes"] = dur
        tools = {"get_weather": {"condition": cond, "precipitation_probability": precip}}
        label = f"type={rt!r} cond={cond!r} precip={precip!r} dur={dur!r}"
        try:
            r = guardrails.validate(rec, tools)
        except Exception as e:
            no_crash.expect(False, f"{label}: {type(e).__name__}: {e}")
            continue
        no_crash.expect(True, "")
        want = oracle_safe_type(rt, cond, precip)
        safe_type.expect(
            r.safe_route_type == want, f"{label}: got {r.safe_route_type}, want {want}"
        )
        keeps_valid.expect(r.safe_route_type in VALID, f"{label}: got {r.safe_route_type!r}")
        try:
            dur_bad = dur is not None and not (5 <= int(dur) <= 300)
        except (TypeError, ValueError):
            dur_bad = True
        should_flag = want != rt or rt not in VALID or dur_bad
        flags.expect(
            r.passed != should_flag, f"{label}: passed={r.passed}, expected flagged={should_flag}"
        )

    for rt in JUNK_ROUTE_TYPES:
        try:
            r = guardrails.validate({"route_type": rt}, {})
            no_crash.expect(
                r.safe_route_type == "metro",
                f"unhashable route_type {rt!r}: got {r.safe_route_type!r}",
            )
        except Exception as e:
            no_crash.expect(False, f"unhashable route_type {rt!r}: {type(e).__name__}: {e}")

    for junk in ("rain", 5, ["x"]):
        try:
            guardrails.validate({"route_type": "bike"}, {"get_weather": junk})
            no_crash.expect(True, "")
        except Exception as e:
            no_crash.expect(False, f"get_weather={junk!r}: {type(e).__name__}: {e}")

    lines_ok = Check("guardrails: metro-line verdict matches the independent oracle")
    stations = [x for x in MG.STATIONS if x != "Largo Town Center"]
    pairs = list(itertools.islice(itertools.permutations(stations, 2), 0, None, 41))
    combos = [[a] for a in MG.LINE_NAMES] + [
        [a, b] for a in MG.LINE_NAMES for b in MG.LINE_NAMES if a != b
    ]
    for (o, d), lines, t in itertools.product(
        pairs, combos, [None, "Rosslyn", "L'Enfant Plaza", "Pentagon"]
    ):
        r = guardrails.validate(
            {
                "route_type": "metro",
                "lines": lines,
                "transfer_station": t,
                "predicted_duration_minutes": 45,
            },
            {},
            origin_station=o,
            destination_station=d,
        )
        got = not any("Invalid metro lines" in v for v in r.violations)
        want = MG.is_valid_route(o, d, lines, t)[0]
        lines_ok.expect(
            got == want, f"{o}->{d} {lines} via {t}: guardrail ok={got}, oracle ok={want}"
        )
    return [safe_type, keeps_valid, flags, no_crash, lines_ok]


# --- 2 & 3. router ------------------------------------------------------------------------
NOW = datetime(2026, 1, 5, 8, 0, tzinfo=ZoneInfo("America/New_York"))


class FakeLLM:
    def __init__(self, result=None, error: Exception | None = None):
        self.result, self.error = result, error

    async def optimize_route(self, **_):
        if self.error:
            raise self.error
        return self.result


def make_router(*, llm=None, precip=0, disruptions=0, weather_cond="clear") -> RouteOptimizer:
    r = RouteOptimizer(engine="llm")
    r.llm = llm or FakeLLM(error=RuntimeError("llm down"))

    async def weather():
        return {"condition": weather_cond, "precipitation_probability": precip}

    async def delays():
        return [{"description": "x", "lines": "BL", "type": "Delay"}] * disruptions

    async def details(route_type, origin, destination):
        return {"route_type": route_type}

    r._get_weather_data, r._get_transit_disruptions, r._get_route_details = weather, delays, details
    return r


async def check_router() -> list[Check]:
    heur = Check("heuristic: decision table (rain x delays)")
    for precip, disruptions in itertools.product([0, 70, 71, 100], [0, 2]):
        heavy = precip > 70
        want = "drive" if disruptions else "metro"  # rain alone -> metro; delays -> drive
        res = await make_router(precip=precip, disruptions=disruptions).get_optimal_route(
            "A", "B", NOW
        )
        got = res["recommended_route"]["route_type"]
        heur.expect(
            res["method"] == "heuristic" and got == want,
            f"precip={precip} delays={disruptions} heavy={heavy}: method={res['method']} route={got}, want {want}",
        )

    chain = Check("fallback chain: always returns a route")
    # LLM down -> heuristic
    res = await make_router().get_optimal_route("A", "B", NOW)
    chain.expect(res["method"] == "heuristic", f"llm down: method={res['method']}")
    # LLM + heuristic data both down -> default metro
    r = make_router()

    async def boom():
        raise RuntimeError("api down")

    r._get_weather_data = boom
    res = await r.get_optimal_route("A", "B", NOW)
    chain.expect(
        res["method"] == "default_metro" and res["recommended_route"]["route_type"] == "metro",
        f"everything down: method={res['method']}",
    )

    junk = Check("agentic path: junk or unsafe LLM output is corrected, not crashed on")
    cases = [
        ("None result", None, 0, "clear", "metro"),
        ("string result", "oops", 0, "clear", "metro"),
        ("list result", [1, 2], 0, "clear", "metro"),
        ("recommendation is a string", {"recommendation": "metro"}, 0, "clear", "metro"),
        (
            "tool_results is a list",
            {"recommendation": {"route_type": "drive"}, "tool_results": []},
            0,
            "clear",
            "drive",
        ),
        ("invalid type", {"recommendation": {"route_type": "teleport"}}, 0, "clear", "metro"),
        (
            "bike in rain",
            {
                "recommendation": {"route_type": "bike"},
                "tool_results": {"get_weather": {"condition": "rain"}},
            },
            0,
            "rain",
            "metro",
        ),
        (
            "walk in storm",
            {
                "recommendation": {"route_type": "walk"},
                "tool_results": {"get_weather": {"condition": "storm"}},
            },
            0,
            "storm",
            "metro",
        ),
        ("safe choice kept", {"recommendation": {"route_type": "bike"}}, 0, "clear", "bike"),
    ]
    for name, llm_result, precip, cond, want in cases:
        r = make_router(llm=FakeLLM(result=llm_result), precip=precip, weather_cond=cond)
        try:
            res = await r.get_optimal_route("A", "B", NOW)
        except Exception as e:
            junk.expect(False, f"{name}: raised {type(e).__name__}: {e}")
            continue
        got = res["recommended_route"]["route_type"]
        # No usable recommendation means the agentic level fails and the heuristic answers instead
        rec = llm_result.get("recommendation") if isinstance(llm_result, dict) else None
        want_method = (
            "agentic_llm" if isinstance(rec, dict) and rec.get("route_type") else "heuristic"
        )
        junk.expect(
            got == want and res["method"] == want_method,
            f"{name}: method={res['method']} route={got}, want {want_method}/{want}",
        )
    return [heur, chain, junk]


# --- 4. fixtures --------------------------------------------------------------------------
def check_fixtures() -> list[Check]:
    c = Check("fixtures: route_test_cases.json well-formed")
    data = json.loads((ROOT / "tests/fixtures/route_test_cases.json").read_text())
    cases = data["test_cases"]
    ids = [t.get("id") for t in cases]
    c.expect(len(ids) == len(set(ids)), "duplicate ids")
    planning = {
        "origin",
        "destination",
        "arrival_time",
        "current_time",
        "weather_condition",
        "temperature_f",
        "incident_count",
    }
    reflection = {
        "origin",
        "destination",
        "recommendation",
    }  # critique cases carry a route to review
    for t in cases:
        need = reflection if "recommendation" in t.get("input", {}) else planning
        missing = need - set(t.get("input", {}))
        c.expect(not missing, f"{t.get('id')}: input missing {sorted(missing)}")
        c.expect(bool(t.get("validation_rules")), f"{t.get('id')}: no validation_rules")
    return [c]


# --- runner -------------------------------------------------------------------------------
# --- 4. scoring model ---------------------------------------------------------------------
def check_scoring() -> list[Check]:
    import math

    from src.routing.scoring import Candidate, Context, choose

    def cands(incidents: int, drive_min: int) -> list[Candidate]:
        alert = 1 if incidents else 0
        return [
            Candidate("metro", 63, 6.75, 1, 17, incidents_on_route=alert),
            Candidate("drive", drive_min, 2.8, free_flow_minutes=22),
            Candidate("bike", 62, 0.0, 0, 62, 62),
            Candidate("bike_metro", 52, 6.75, 1, 16, 10, incidents_on_route=alert),
        ]

    safe = Check("scoring: never picks a mode the safety oracle forbids")
    sums = Check("scoring: probabilities sum to 1 and terms sum to cost")
    rain = Check("scoring: more rain never lowers an exposed option's cost")
    determ = Check("scoring: same inputs give identical decisions")

    grid = itertools.product(
        ["clear", "rain", "snow", "storm", "Storm", "unknown"],
        [0, 50, 71, 100],
        [10, 25, 60],
        [0, 20, 40],
        [0, 1],
        [0, 30, 200],
        [(), ("metro", "bike"), ("bike", "bike_metro")],
        [22, 40, 70],
    )
    for cond, precip, temp, wind, inc, bonus, prefs, drive_min in grid:
        ctx = Context(
            condition=cond,
            precip_probability=precip,
            temperature_f=temp,
            wind_mph=wind,
            bike_bonus_minutes=bonus,
            preferred_modes=prefs,
        )
        d = choose(cands(inc, drive_min), ctx)
        tag = f"{cond}/{precip}%/{temp}F/{wind}mph/bonus{bonus}/{prefs}"
        if not d.all_infeasible:
            safe.expect(
                oracle_safe_type(d.chosen.mode, cond, precip) == d.chosen.mode,
                f"{tag}: chose {d.chosen.mode}",
            )
        feas = [r for r in d.ranked if r.feasible] or d.ranked
        ok = math.isclose(sum(r.probability for r in feas), 1.0) and all(
            math.isclose(sum(r.terms.values()), r.cost) for r in d.ranked
        )
        sums.expect(ok, tag)
        determ.expect(d.as_dict() == choose(cands(inc, drive_min), ctx).as_dict(), tag)

    for mode_idx in (0, 3):  # metro, bike_metro: the ones that include walking/riding
        base = cands(0, 34)[mode_idx]
        costs = []
        for p in range(0, 101, 10):
            d = choose([base, *cands(0, 34)[1:2]], Context(precip_probability=p))
            costs.append(next(r.cost for r in d.ranked if r.mode == base.mode))
        rain.expect(costs == sorted(costs), f"{base.mode}: {costs}")
    return [safe, sums, rain, determ]


async def main() -> int:
    logging.disable(
        logging.CRITICAL
    )  # the app logs every expected fallback; keep the report readable
    checks = [*check_guardrails(), *await check_router(), *check_fixtures(), *check_scoring()]
    lines = ["| Check | Passed | Total |", "|---|---|---|"]
    for c in checks:
        lines.append(f"| {c.name} | {c.passed} | {c.total} |")
    table = "\n".join(lines)
    print(table)
    bad = [c for c in checks if c.failures]
    for c in bad:
        print(f"\nFAIL {c.name} ({len(c.failures)} of {c.total})")
        for f in c.failures[:8]:
            print(f"  - {f}")
        if len(c.failures) > 8:
            print(f"  ... and {len(c.failures) - 8} more")
    if "--write" in sys.argv:
        (ROOT / "eval/SMOKE_RESULTS.md").write_text(
            "# Smoke results\n\nGenerated by `eval/smoke.py`. Offline; every floor is 100%.\n\n"
            + table
            + "\n"
        )
    print("\nOK" if not bad else f"\n{len(bad)} check(s) FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
