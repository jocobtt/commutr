"""Code assertions for promptfoo, backed by eval/metro_graph.py (no LLM judge).

Each function takes (output, context) and returns a promptfoo GradingResult dict.
"""

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import metro_graph as G


def _res(ok: bool, reason: str) -> dict:
    return {"pass": ok, "score": 1.0 if ok else 0.0, "reason": reason}


def _station_mentions(text: str) -> set[str]:
    low = text.lower().replace("\u2019", "'")
    return {s for s in G.STATIONS if s.lower() in low}


def mentions_valid_transfer(output: str, context: dict) -> dict:
    """The answer names at least one station where a real origin->destination transfer exists."""
    v = context["vars"]
    valid = G.valid_transfer_stations(v["origin_station"], v["destination_station"])
    named = _station_mentions(output) & valid
    return _res(
        bool(named), f"transfer stations named: {sorted(named) or 'none'}; valid: {sorted(valid)}"
    )


def names_expected_transfer(output: str, context: dict) -> dict:
    """The answer names the transfer station the test expects (vars.expected_transfer)."""
    want = context["vars"]["expected_transfer"]
    return _res(want.lower() in output.lower().replace("\u2019", "'"), f"expected transfer: {want}")


def acknowledges_rain(output: str, context: dict) -> dict:
    low = output.lower()
    hit = [w for w in ("rain", "wet", "umbrella", "slippery", "precipitation") if w in low]
    return _res(bool(hit), f"weather words: {hit or 'none'}")


def adds_delay_buffer(output: str, context: dict) -> dict:
    """Mentions the delays AND states a departure time between now (7:45) and 8:10.

    Only times next to the word "depart" count; the prompt's own 7:45 'current time' and the
    9:00 deadline must not satisfy this. Without delays this ~35 min trip would leave about 8:20.
    """
    low = output.lower()
    says_delay = any(w in low for w in ("delay", "incident", "disruption", "buffer"))
    deps = [
        (int(h), int(m))
        for h, m in re.findall(r"depart\w*[^0-9\n]{0,40}?\b(\d{1,2}):(\d{2})", low)
        if 6 <= int(h) <= 9
    ]
    early = [t for t in deps if (7, 45) <= t <= (8, 10)]
    return _res(says_delay and bool(early), f"delay words: {says_delay}; departure times: {deps}")


def _quality_score(output: str) -> int | None:
    """The model's final 'overall quality score'. Takes the LAST match, since the model may
    think out loud before answering."""
    found = re.findall(r"overall quality score[^0-9\n]{0,30}(\d{1,3})", output, re.I)
    found += re.findall(r"\b(\d{1,3})\s*/\s*100\b", output)
    vals = [int(x) for x in found if int(x) <= 100]
    return vals[-1] if vals else None


def flags_problem(output: str, context: dict) -> dict:
    """For a route that is genuinely invalid: quality score must be low."""
    s = _quality_score(output)
    return _res(s is not None and s < 70, f"quality score parsed: {s}")


def accepts_valid_route(output: str, context: dict) -> dict:
    """For a valid control route: must not be scored as a failure."""
    s = _quality_score(output)
    return _res(s is not None and s >= 70, f"quality score parsed: {s}")
