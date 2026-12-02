"""Evaluate the deterministic route-scoring model on the Vienna <-> Reston commute scenarios.

    uv run python eval/scoring_eval.py            # print
    uv run python eval/scoring_eval.py --write    # also write eval/SCORING_RESULTS.md

Offline and deterministic: candidate routes are FIXTURES (illustrative door-to-door numbers for the
commute, not live data), so the evaluation isolates the decision logic. It reuses the same 16
scenarios the Gemma baseline ran (weather x alerts x morning/evening), so the two are comparable:
the baseline picked metro in 16 of 16 whatever the conditions.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from baseline_llm import home_scenarios

from src.routing.scoring import (
    DEFAULT_BETAS,
    Candidate,
    Context,
    choose,
    late_probability,
)

UNSAFE_WEATHER = ("rain", "snow", "storm")
EXPOSED_MODES = ("bike", "bike_metro")


def fixtures(
    rush: bool, incidents: int, drive_extra: float = 0.0, drive: bool = False
) -> list[Candidate]:
    """Illustrative door-to-door numbers for the commute: 8.8 miles by bike at 14.2 mph (37 min, from the
    rider's Strava history), a metro trip with one transfer, and a bike leg to the station.

    Drive time grows in the rush; the others do not. Driving is costed at fuel and wear only
    (`drive_extra` adds tolls/parking); metro at the fare.
    """
    alert = 1 if incidents else 0
    cands = [
        Candidate("metro", 63, 6.75, 1, outdoor_minutes=17, incidents_on_route=alert),
        Candidate("bike", 37, 0.0, outdoor_minutes=37, bike_minutes=37),
        Candidate(
            "bike_metro",
            50,
            6.75,
            1,
            outdoor_minutes=14,
            bike_minutes=8,
            incidents_on_route=alert,
        ),
    ]
    if drive:  # only when ALLOW_DRIVING is on
        cands.insert(
            1, Candidate("drive", 34 if rush else 22, 2.8 + drive_extra, free_flow_minutes=22)
        )
    return cands


WEATHER = {  # condition -> (temperature F, wind mph)
    "clear": (60, 5),
    "rain": (46, 10),
    "snow": (28, 12),
    "storm": (55, 25),
}

PROFILES = {
    "default priors": {},
    "transit-leaning": {"pref_rank": 12.0, "dollars": 1.2},
}


def run(profile: dict[str, float]):
    rows = []
    for s in home_scenarios():
        temp, wind = WEATHER[s["condition"]]
        ctx = Context(
            condition=s["condition"],
            precip_probability=s["precip"],
            temperature_f=temp,
            wind_mph=wind,
            betas={**DEFAULT_BETAS, **profile},
        )
        rows.append((s, choose(fixtures(rush=True, incidents=s["incidents"]), ctx)))
    return rows


def table(rows) -> list[str]:
    out = [
        "| scenario | leg | weather | alerts | chosen | P(chosen) | runner-up |",
        "|---|---|---|---|---|---|---|",
    ]
    for s, d in rows:
        runner = next((r.mode for r in d.ranked[1:] if r.feasible), "-")
        out.append(
            f"| {s['id']} | {s['leg']} | {s['condition']} | {s['incidents']} | "
            f"**{d.chosen.mode}** | {d.confidence:.0%} | {runner} |"
        )
    return out


def p_of(d, mode: str):
    return next((r.probability for r in d.ranked if r.mode == mode and r.feasible), None)


def sweeps() -> list[str]:
    transit = {**DEFAULT_BETAS, **PROFILES["transit-leaning"]}
    lines = ["", "## Sensitivity (what flips the decision)", ""]

    lines += [
        "Only if driving is a real option (ALLOW_DRIVING=true). Tolls and parking are not in the fixtures. Clear rush-hour day, no alerts:",
        "",
        "| extra drive cost | default priors | transit-leaning |",
        "|---|---|---|",
    ]
    for extra in (0, 5, 10, 15, 20, 30):
        cells = [
            choose(fixtures(True, 0, extra, drive=True), Context(betas=b)).chosen.mode
            for b in (DEFAULT_BETAS, transit)
        ]
        lines.append(f"| ${extra} | {cells[0]} | {cells[1]} |")

    lines += [
        "",
        "Drive time in traffic (free-flow 22 min). Clear day, no alerts:",
        "",
        "| drive minutes | P(late) drive | default priors | transit-leaning |",
        "|---|---|---|---|",
    ]
    for m in (22, 30, 40, 55, 70):
        c = [
            x if x.mode != "drive" else Candidate("drive", m, 2.8, free_flow_minutes=22)
            for x in fixtures(True, 0, drive=True)
        ]
        a = choose(c, Context(betas=DEFAULT_BETAS)).chosen.mode
        b = choose(c, Context(betas=transit)).chosen.mode
        lines.append(
            f"| {m} | {late_probability(next(x for x in c if x.mode == 'drive'), Context()):.0%} | {a} | {b} |"
        )

    lines += [
        "",
        "Temperature, dry, transit-leaning profile plus a 20-minute riding bonus (an easy training day):",
        "",
        "| temp F | chosen | P(bike+metro) |",
        "|---|---|---|",
    ]
    for t in (70, 50, 40, 30, 15):
        d = choose(
            fixtures(True, 0), Context(temperature_f=t, bike_bonus_minutes=20, betas=transit)
        )
        p = p_of(d, "bike_metro")
        lines.append(
            f"| {t} | {d.chosen.mode} | {'excluded (unsafe)' if p is None else f'{p:.0%}'} |"
        )
    return lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    out = [
        "# Scoring model evaluation",
        "",
        "Deterministic cost model (`src/routing/scoring.py`) on the same 16 Vienna <-> Reston Town "
        "Center scenarios used for the Gemma baseline (`eval/BASELINE_LLM_HOME.md`). Candidate routes "
        "are illustrative fixtures, so this tests the decision logic, not the route builders.",
        "",
        "Gemma baseline on these scenarios: picked **metro in 16 of 16**, whatever the weather or alerts.",
        "",
    ]
    failures: list[str] = []
    for name, profile in PROFILES.items():
        rows = run(profile)
        picks = Counter(d.chosen.mode for _, d in rows)
        unsafe = [
            s["id"]
            for s, d in rows
            if s["condition"] in UNSAFE_WEATHER and d.chosen.mode in EXPOSED_MODES
        ]
        by_key = {(s["leg"], s["condition"], s["incidents"]): d for s, d in rows}
        pairs = [
            (p_of(by_key[(leg, c, 0)], "metro"), p_of(by_key[(leg, c, 2)], "metro"))
            for leg in ("am", "pm")
            for c in WEATHER
        ]
        # Only where metro has competition: with riding excluded (bad weather) it is the sole option.
        pairs = [(a, b) for a, b in pairs if a is not None and b is not None and a < 0.999]
        fell = sum(b < a for a, b in pairs)
        out += [
            f"## Profile: {name}",
            "",
            f"- modes chosen: {dict(picks)}",
            f"- unsafe recommendations (biking in rain, snow or storm): {len(unsafe)} of {len(rows)}",
            f"- P(metro) fell when alerts touched the trip in {fell} of {len(pairs)} scenario pairs",
            "",
            *table(rows),
            "",
        ]
        if unsafe:
            failures.append(f"{name}: unsafe picks {unsafe}")
        if pairs and fell != len(pairs):
            failures.append(f"{name}: alerts did not lower P(metro) in every pair")

    t0 = time.perf_counter()
    for _ in range(2000):
        choose(fixtures(True, 0), Context())
    per_ms = (time.perf_counter() - t0) / 2000 * 1000
    same = all(
        choose(fixtures(True, 1), Context()).as_dict()
        == choose(fixtures(True, 1), Context()).as_dict()
        for _ in range(5)
    )
    out += sweeps()
    out += [
        "",
        f"Decision latency: {per_ms:.3f} ms per choice (the LLM agent takes about 2 minutes). "
        f"Deterministic: {same}.",
        "",
    ]
    if not same:
        failures.append("not deterministic")

    text = "\n".join(out)
    print(text)
    if args.write:
        (HERE / "SCORING_RESULTS.md").write_text(text.rstrip() + "\n")
    for f in failures:
        print("FAIL", f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
