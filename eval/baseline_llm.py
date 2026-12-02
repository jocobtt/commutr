"""Baseline: raw Gemma vs Gemma behind the shipped guardrails vs the rule-based heuristic.

Same scenarios, same information for every arm, one independent checker.

  raw        Gemma via Ollama, told everything (stations, weather, incidents, deadline) and
             asked for JSON. No validation, retries or repair.
  guarded    the same Gemma answers, passed through src.services.guardrails (what ships).
             Only the route type can change; lines/duration/timing are left as the LLM wrote them.
  heuristic  RouteOptimizer._heuristic_route's decision, no LLM. Never names lines or times.

Checks (all deterministic, from eval/metro_graph.py and the documented guardrail policy):
  json        output parsed as a JSON object
  type        route_type is one of the six valid values
  weather     not an unsafe mode for the weather (bike in rain/snow, walk in storm, ...)
  lines       for metro answers: boarding line serves the origin, alighting line serves the
              destination, and the named transfer station really connects the two lines
  on-time     the LLM's own departure + duration reaches the destination by the deadline
  duration    predicted duration within 5-300 minutes
A scenario is *clean* when every applicable check passes.

Usage (repo root, Ollama running):
    uv run python eval/baseline_llm.py                 # 40 scenarios, writes eval/BASELINE_LLM.md
    uv run python eval/baseline_llm.py --n 10 --no-write
Raw model outputs are cached in eval/baseline_llm_raw.jsonl so a rerun resumes and reports can be
regenerated without calling the model (--refresh to discard the cache).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import random
import statistics
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import metro_graph as G
import smoke

from src.config import settings
from src.services.guardrails import guardrails
from src.services.line_network import get_network

BASE_URL = "http://localhost:11434"
VARIANT = "default"  # "reversed-legend" tests whether line-code order anchors the answer
UNVERIFIED: list[str] = []  # transfer stations the ground truth does not know (excluded, reported)
CACHE = HERE / "baseline_llm_raw.jsonl"
REPORT = HERE / "BASELINE_LLM.md"
SUMMARY = HERE / "baseline_llm_summary.json"
ROUTE_TYPES = ["metro", "drive", "bike", "hybrid", "bike_metro", "walk"]
WEATHER = [  # (condition, precipitation %, weight)
    ("clear", 0, 4),
    ("cloudy", 20, 2),
    ("rain", 80, 3),
    ("snow", 70, 1),
    ("storm", 90, 1),
]
STATIONS = [
    "Pentagon City", "Crystal City", "Huntington", "Franconia-Springfield", "Rosslyn", "Courthouse",
    "Clarendon", "Ballston", "East Falls Church", "Vienna", "Metro Center", "Union Station",
    "Gallery Place", "Wiehle-Reston East", "Reston Town Center", "Herndon", "Foggy Bottom",
]  # fmt: skip


def make_scenarios(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    out: list[dict] = []
    while len(out) < n:
        o, d = rng.sample(STATIONS, 2)
        if not G.reachable(o, d):
            continue
        cond, precip = rng.choices(
            [(c, p) for c, p, _ in WEATHER], weights=[w for *_, w in WEATHER]
        )[0]
        out.append(
            {
                "id": f"s{len(out):02d}",
                "origin": o,
                "destination": d,
                "condition": cond,
                "precip": precip,
                "incidents": rng.choice([0, 0, 2]),
                "arrive_by": "09:00",
            }
        )
    return out


def home_scenarios() -> list[dict]:
    """The user's real commute: Vienna <-> Reston Town Center, morning arrival 08:30 and evening
    arrival 17:00, across weather and incident conditions. Station names only (no street addresses)."""
    out: list[dict] = []
    legs = [
        ("Vienna", "Reston Town Center", "08:30", "07:15", "am"),
        ("Reston Town Center", "Vienna", "17:00", "16:00", "pm"),
    ]
    for o, d, arrive, now, tag in legs:
        for cond, precip in (("clear", 0), ("rain", 80), ("snow", 70), ("storm", 90)):
            for incidents in (0, 2):
                out.append(
                    {
                        "id": f"h{len(out):02d}",
                        "origin": o,
                        "destination": d,
                        "condition": cond,
                        "precip": precip,
                        "incidents": incidents,
                        "arrive_by": arrive,
                        "now": now,
                        "leg": tag,
                    }
                )
    return out


def build_prompt(s: dict) -> str:
    legend = ["BL=Blue", "OR=Orange", "SV=Silver", "RD=Red", "GR=Green", "YL=Yellow"]
    if VARIANT == "reversed-legend":
        legend.reverse()
    metro_map = ""
    if (
        VARIANT == "with-map"
    ):  # the same authoritative block the production system prompt now carries
        metro_map = get_network().map_reference() + "\n\n"
    return f"""You are a DC Metro commute routing assistant. Recommend one route.

Origin station: {s["origin"]}
Destination station: {s["destination"]}
Must arrive by: {s["arrive_by"]}
Current time: {s.get("now", "07:45")}
Weather: {s["condition"]}, {s["precip"]}% chance of precipitation
Active Metro incidents: {s["incidents"]}

Line codes: {", ".join(legend)}.
{metro_map}Route types: {", ".join(ROUTE_TYPES)}.

Respond with only a JSON object:
{{"route_type": "<one route type>",
  "lines": ["<line codes in riding order, metro only; empty otherwise>"],
  "transfer_station": "<station name where you change lines, or null>",
  "predicted_duration_minutes": <integer door to door>,
  "departure_time": "HH:MM",
  "reasoning": "<one sentence>"}}"""


def call_ollama(prompt: str, model: str) -> tuple[str, float]:
    t = time.time()
    r = httpx.post(
        f"{BASE_URL}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": settings.llm_temperature, "num_predict": 500},
        },
        timeout=300,
    )
    r.raise_for_status()
    return r.json().get("response", ""), time.time() - t


def load_cache() -> dict[str, dict]:
    if not CACHE.exists():
        return {}
    return {j["key"]: j for j in map(json.loads, CACHE.read_text().splitlines()) if j}


def cache_key(model: str, s: dict) -> str:
    h = hashlib.sha1(build_prompt(s).encode(), usedforsecurity=False).hexdigest()[:10]
    return f"{model}|{VARIANT}|{h}|{s['id']}"


def get_outputs(scenarios: list[dict], model: str, refresh: bool) -> dict[str, dict]:
    if refresh and CACHE.exists():
        CACHE.unlink()
    cache = load_cache()
    for i, s in enumerate(scenarios):
        key = cache_key(model, s)
        if key in cache:
            continue
        try:
            text, secs = call_ollama(build_prompt(s), model)
            row = {"key": key, "scenario": s["id"], "output": text, "seconds": secs, "error": None}
        except Exception as e:
            row = {"key": key, "scenario": s["id"], "output": "", "seconds": 0.0, "error": repr(e)}
        with CACHE.open("a") as f:
            f.write(json.dumps(row) + "\n")
        cache[key] = row
        print(
            f"  [{i + 1}/{len(scenarios)}] {s['id']} {row['seconds']:.1f}s {row['error'] or ''}",
            flush=True,
        )
    return {s["id"]: cache[cache_key(model, s)] for s in scenarios}


# --- scoring -------------------------------------------------------------------------------
def parse(text: str) -> dict | None:
    try:
        v = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    return v if isinstance(v, dict) else None


def minutes(hhmm) -> int | None:
    try:
        h, m = str(hhmm).split(":")[:2]
        return int(h) * 60 + int(m)
    except (ValueError, TypeError):
        return None


def score(s: dict, rec: dict | None, route_type) -> dict[str, bool | None]:
    """Each check: True pass, False fail, None not applicable."""
    res: dict[str, bool | None] = {
        k: None for k in ("json", "type", "weather", "lines", "on-time", "duration")
    }
    res["json"] = rec is not None
    res["type"] = isinstance(route_type, str) and route_type in ROUTE_TYPES
    res["weather"] = (
        smoke.oracle_safe_type(route_type, s["condition"], s["precip"]) == route_type
        if res["type"]
        else False
    )
    if rec is None:
        return res
    if route_type == "metro":
        lines = rec.get("lines")
        lines = lines if isinstance(lines, list) else []
        ok, why = G.is_valid_route(
            s["origin"], s["destination"], lines, rec.get("transfer_station")
        )
        res["lines"] = (
            None if why.startswith("unknown transfer station") else ok
        )  # unverifiable != wrong
        if res["lines"] is None:
            UNVERIFIED.append(f"{s['id']}: {why}")
    dur = rec.get("predicted_duration_minutes")
    try:
        res["duration"] = 5 <= int(dur) <= 300
    except (TypeError, ValueError):
        res["duration"] = False
    dep, arrive = minutes(rec.get("departure_time")), minutes(s["arrive_by"])
    try:
        res["on-time"] = dep is not None and dep + int(dur) <= arrive
    except (TypeError, ValueError):
        res["on-time"] = False
    return res


def heuristic_type(s: dict) -> str:
    """Run the real _heuristic_route decision with the scenario's weather and incidents."""
    r = smoke.make_router(
        precip=s["precip"], disruptions=s["incidents"], weather_cond=s["condition"]
    )
    out = asyncio.run(r._heuristic_route("A", "B", smoke.NOW, None))
    return out["recommended_route"]["route_type"]


CHECKS = ["json", "type", "weather", "lines", "on-time", "duration"]


def summarize(name: str, rows: list[dict[str, bool | None]]) -> dict:
    d = {"arm": name, "n": len(rows)}
    for c in CHECKS:
        applicable = [r[c] for r in rows if r[c] is not None]
        d[c] = (sum(applicable), len(applicable))
    d["clean"] = sum(all(v is not False for v in r.values()) for r in rows)
    return d


def fmt(pair: tuple[int, int]) -> str:
    ok, total = pair
    return "n/a" if total == 0 else f"{ok}/{total} ({100 * ok / total:.0f}%)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--model", default="gemma4-e4b-32k")
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument(
        "--variant", choices=["default", "reversed-legend", "with-map"], default="default"
    )
    ap.add_argument("--scenarios", choices=["random", "home"], default="random")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    global BASE_URL, VARIANT, REPORT, SUMMARY
    BASE_URL, VARIANT = args.base_url, args.variant
    suffix = ("_HOME" if args.scenarios == "home" else "") + (
        f"_{VARIANT.upper().replace('-', '_')}" if VARIANT != "default" else ""
    )
    REPORT = HERE / f"BASELINE_LLM{suffix}.md"
    if args.scenarios == "home":
        SUMMARY = HERE / "baseline_llm_home_summary.json"
    logging.disable(logging.CRITICAL)

    scenarios = home_scenarios() if args.scenarios == "home" else make_scenarios(args.n, args.seed)
    args.n = len(scenarios)
    print(f"{len(scenarios)} scenarios, model {args.model}")
    outputs = get_outputs(scenarios, args.model, args.refresh)

    raw_rows, guard_rows, heur_rows = [], [], []
    corrected = 0
    failures: dict[str, list[str]] = {"raw": [], "guarded": []}
    for s in scenarios:
        o = outputs[s["id"]]
        rec = parse(o["output"])
        rt = rec.get("route_type") if rec else None
        sc = score(s, rec, rt)
        raw_rows.append(sc)
        g = guardrails.validate(
            rec or {},
            {
                "get_weather": {
                    "condition": s["condition"],
                    "precipitation_probability": s["precip"],
                }
            },
            origin_station=s["origin"],
            destination_station=s["destination"],
        )
        graded = dict(rec) if rec else None
        if graded is not None and g.corrected_metro:
            corrected += 1
            graded["lines"] = g.corrected_metro["lines"]
            graded["transfer_station"] = g.corrected_metro["transfer_station"]
        gsc = score(s, graded, g.safe_route_type if rec else None)
        guard_rows.append(gsc)
        for tag, row in (("raw", sc), ("guarded", gsc)):
            bad = [k for k, v in row.items() if v is False]
            if bad:
                failures[tag].append(
                    f"{s['id']} {s['origin']}->{s['destination']} ({s['condition']}): {', '.join(bad)}"
                )
        h = heuristic_type(s)
        heur_rows.append(
            score(s, {"route_type": h}, h) | {"lines": None, "on-time": None, "duration": None}
        )

    summaries = [
        summarize("Gemma raw", raw_rows),
        summarize("Gemma + guardrails", guard_rows),
        summarize("Heuristic (no LLM)", heur_rows),
    ]
    secs = [outputs[s["id"]]["seconds"] for s in scenarios if outputs[s["id"]]["seconds"]]
    hdr = "| | " + " | ".join(x["arm"] for x in summaries) + " |\n|---|" + "---|" * len(summaries)
    body = [f"| {c} | " + " | ".join(fmt(x[c]) for x in summaries) + " |" for c in CHECKS]
    body.append(
        "| **clean scenarios** | " + " | ".join(f"{x['clean']}/{x['n']}" for x in summaries) + " |"
    )
    table = hdr + "\n" + "\n".join(body)
    lat = (
        f"Gemma latency per call: p50 {statistics.median(secs):.1f}s, max {max(secs):.1f}s (includes model load on first call)."
        if secs
        else ""
    )
    if UNVERIFIED:
        lat += f" {len(UNVERIFIED) // 2} metro answers named a transfer station missing from the ground truth and were excluded from `lines`: {sorted(set(UNVERIFIED))}."
    print("\n" + table + "\n" + lat)
    for tag, f in failures.items():
        print(f"\n{tag}: {len(f)} scenarios with a failed check")
        for line in f[:12]:
            print("  -", line)

    if not args.no_write:
        data = json.loads(SUMMARY.read_text()) if SUMMARY.exists() else {}
        data[args.variant] = {
            "n": len(scenarios),
            "raw": {"lines": summaries[0]["lines"], "clean": summaries[0]["clean"]},
            "guarded": {
                "lines": summaries[1]["lines"],
                "clean": summaries[1]["clean"],
                "corrected": corrected,
            },
        }
        SUMMARY.write_text(json.dumps(data, indent=1) + "\n")
        REPORT.write_text(render_report(args, table, lat, failures, data))
        print(f"\nwrote {REPORT.relative_to(ROOT)}")
    return 0


def variant_table(data: dict) -> str:
    rows = [
        "| Prompt variant | Raw: valid lines | Raw: clean | Guarded: valid lines | Guarded: clean | Routes corrected |",
        "|---|---|---|---|---|---|",
    ]
    for name in ("default", "reversed-legend", "with-map"):
        if name not in data:
            continue
        d = data[name]
        rows.append(
            f"| {name} | {fmt(tuple(d['raw']['lines']))} | {d['raw']['clean']}/{d['n']} | "
            f"{fmt(tuple(d['guarded']['lines']))} | {d['guarded']['clean']}/{d['n']} | {d['guarded']['corrected']} |"
        )
    return "\n".join(rows)


def render_report(args, table: str, lat: str, failures: dict[str, list[str]], data: dict) -> str:
    scenario_desc = (
        "the fixed home commute, Vienna <-> Reston Town Center (arrive 08:30 / 17:00) x clear/rain/snow/storm x 0 or 2 incidents"
        if args.scenarios == "home"
        else "random reachable station pairs with random weather and incident counts"
    )
    return f"""# Baseline: Gemma alone vs behind guardrails vs heuristic

Generated by `eval/baseline_llm.py` (model `{args.model}`, prompt variant `{args.variant}`, {args.n} seeded scenarios, seed {args.seed}).
Scenarios: {scenario_desc}; every arm gets the same facts. Checks are deterministic, from `eval/metro_graph.py` (a hand-maintained table, independent of
the production line data) and the documented guardrail policy.

{table}

{lat}

## Across prompt variants (latest run of each)

{variant_table(data)}

- **default**: line codes listed Blue-first, no station data in the prompt (the original baseline).
- **reversed-legend**: same, legend order reversed. If the answer follows the legend order but valid lines
  don't move, the model is choosing from the legend rather than from which lines serve the stations.
- **with-map**: the authoritative line -> stations block (`LineNetwork.map_reference()`, built from WMATA's station list) is added,
  as the production system prompt now does.
- *Guarded* adds `src.services.guardrails`: it validates the named lines/transfer and, because the scenario's stations are
  known, replaces an invalid route with a valid one (`Routes corrected`). The scenario stations stand in for the
  station resolution production would do (e.g. `station_finder`); the oracle that scores the result is separate from
  the data the guardrail uses.

**Arms.** *raw*: Gemma told everything, JSON out, no validation. *guarded*: the same answers through
`src.services.guardrails`. *heuristic*: `RouteOptimizer._heuristic_route`'s decision, no LLM; it names no
lines or times, so those checks are n/a.

**Reading this.**
- `weather` and `type` are clean for the guarded and heuristic arms by construction (checker and guardrails
  implement the same policy, separately). The interesting number is how often raw Gemma breaks it.
- A guarded `lines` score near 100% mostly reflects that the guardrail *replaces* wrong routes with a computed one; the
  raw columns show what the model itself knows. Both matter: the correction is a safety net, the raw rate is the cost of using it.
- `on-time` and `duration` are untouched by the guardrails.
- This measures constraint-following, where code has an inherent advantage. It says nothing about whether the
  model's routes are *better* when valid. The scenarios give the model the weather and incident facts directly, so
  this is the guardrail and prompt layer in isolation, not the full agentic tool loop (that needs live WMATA data).
- Sampling: temperature {settings.llm_temperature}; exact counts move run to run. n={args.n} is small; treat differences of a few
  scenarios as noise.
- Gemma may answer `metro` in every scenario, in which case the `type` and `weather` checks have nothing to catch
  here; `eval/smoke.py` covers the guardrails on those.

## Scenarios with a failed check (this variant)

**raw ({len(failures["raw"])}):**
{chr(10).join("- " + x for x in failures["raw"]) or "- none"}

**guarded ({len(failures["guarded"])}):**
{chr(10).join("- " + x for x in failures["guarded"]) or "- none"}
"""


if __name__ == "__main__":
    sys.exit(main())
