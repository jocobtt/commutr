"""Does a WMATA incident touch the stations a trip actually uses?

WMATA reports incidents per LINE ("SV;"), with the affected stretch only in the description
("single tracking between McPherson Square and Smithsonian"). A Silver Line alert on the far side
of downtown says nothing about Vienna to Reston, so a model that reasons from the raw alert
decides on something irrelevant.

classify() returns one of:
    on_your_route      the incident names stations your trip passes through
    not_on_your_route  it names stations, none of them on your trip (or only other lines)
    unknown            the text names no stations, or the path lookup failed; assume it may matter

Station order comes from WMATA's own path endpoint (passed in as `path_fn`), so nothing about
line geometry is hardcoded here.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from src.services.line_network import _ALIASES, LineNetwork, _norm

logger = logging.getLogger(__name__)

ON_ROUTE = "on_your_route"
NOT_ON_ROUTE = "not_on_your_route"
UNKNOWN = "unknown"

# async (from_station, to_station, line_code) -> official station names along that stretch
PathFn = Callable[[str, str, str], Awaitable[list[str]]]

_BETWEEN = re.compile(r"\bbetween\b", re.I)
_FROM = re.compile(r"\bfrom\b", re.I)
_ONLY = re.compile(r"^\W{0,3}only\b", re.I)


@dataclass(frozen=True)
class Relevance:
    verdict: str
    reason: str


def _name_forms(net: LineNetwork) -> list[tuple[str, str]]:
    """(normalised text form, official name) pairs, longest first so 'Metro Center' beats 'Center'."""
    forms = {_norm(n): n for n in net.stations}
    for alias, official in _ALIASES.items():
        if official in net.stations:
            forms.setdefault(alias, official)
    return sorted(forms.items(), key=lambda kv: -len(kv[0]))


def mentioned_stations(text: str, net: LineNetwork) -> list[tuple[int, int, str]]:
    """Stations named in `text` as (start, end, official name), in reading order. Offsets are
    into the normalised text returned by normalise_text()."""
    t = normalise_text(text)
    taken: list[tuple[int, int]] = []
    found: list[tuple[int, int, str]] = []
    for form, official in _name_forms(net):
        for m in re.finditer(rf"(?<![a-z0-9]){re.escape(form)}(?![a-z0-9])", t):
            s, e = m.span()
            if any(s < te and e > ts for ts, te in taken):
                continue
            taken.append((s, e))
            found.append((s, e, official))
    return sorted(found)


def normalise_text(text: str) -> str:
    """Lowercase, drop 'metro/station' filler and punctuation like line_network._norm, but keep
    sentence punctuation as spaces so offsets stay meaningful."""
    return _norm(text)


def parse_spans(text: str, net: LineNetwork):
    """Split an incident's stations into stretches and single stations.

    Returns (spans, only_spans, singles): `spans` are (a, b) stretches introduced by "between a and
    b" / "from a to b"; `only_spans` are those followed by "only" ("operating between a and b
    only": a description of where service still runs, not of the problem); `singles` are other
    named stations.
    """
    t = normalise_text(text)
    mentions = mentioned_stations(text, net)
    used: set[int] = set()
    spans: list[tuple[str, str]] = []
    only_spans: list[tuple[str, str]] = []
    for pattern in (_BETWEEN, _FROM):
        for m in pattern.finditer(t):
            after = [i for i, (s, _e, _n) in enumerate(mentions) if s >= m.end() and i not in used]
            if len(after) < 2 or mentions[after[0]][0] - m.end() > 6:
                continue
            i, j = after[0], after[1]
            a, b = mentions[i][2], mentions[j][2]
            used.update((i, j))
            tail = t[mentions[j][1] : mentions[j][1] + 12]
            (only_spans if _ONLY.match(tail) else spans).append((a, b))
    singles = [n for i, (_s, _e, n) in enumerate(mentions) if i not in used]
    return spans, only_spans, singles


async def trip_stations(plan: dict, net: LineNetwork, path_fn: PathFn) -> set[str]:
    """Every station the planned trip passes through (board, intermediate stops, transfer, alight)."""
    lines = plan["lines"]
    board, alight, transfer = (
        plan["board_station"],
        plan["alight_station"],
        plan["transfer_station"],
    )
    legs = (
        [(board, transfer, lines[0]), (transfer, alight, lines[1])]
        if transfer and len(lines) > 1
        else [(board, alight, lines[0])]
    )
    out: set[str] = set()
    for a, b, line in legs:
        out.update(await path_fn(a, b, line))
    return out


async def classify(
    description: str,
    incident_lines: list[str],
    plan: dict,
    stations_on_trip: set[str],
    net: LineNetwork,
    path_fn: PathFn,
) -> Relevance:
    """Is this incident on the trip described by `plan`?"""
    if incident_lines and not set(incident_lines) & set(plan["lines"]):
        return Relevance(NOT_ON_ROUTE, "affects a line your trip does not use")

    spans, only_spans, singles = parse_spans(description, net)
    if not spans and not singles and not only_spans:
        return Relevance(UNKNOWN, "alert names no stations")

    try:
        for a, b in spans:
            line = next(
                (
                    c
                    for c in dict.fromkeys([*incident_lines, *plan["lines"]])
                    if c in net.lines_at(a) and c in net.lines_at(b)
                ),
                None,
            )
            if line is None:
                return Relevance(UNKNOWN, f"cannot place the stretch {a} to {b} on one line")
            stretch = set(await path_fn(a, b, line))
            if stretch & stations_on_trip:
                return Relevance(ON_ROUTE, f"stretch {a} to {b} overlaps your trip")
    except Exception as e:
        logger.warning("Incident stretch lookup failed: %s", e)
        return Relevance(UNKNOWN, "could not look up the affected stretch")

    for name in singles:
        if name in stations_on_trip:
            return Relevance(ON_ROUTE, f"{name} is on your trip")

    if spans or singles:
        named = ", ".join(sorted({n for ab in spans for n in ab} | set(singles)))
        return Relevance(NOT_ON_ROUTE, f"affects {named}, not stations on your trip")
    # Only "service operates between A and B only": cannot tell without knowing the rest
    return Relevance(UNKNOWN, "describes where service still runs, not what is disrupted")


def wmata_path_fn(client, net: LineNetwork) -> PathFn:
    """A PathFn backed by WMATA's jPath endpoint."""

    async def path(a: str, b: str, line: str) -> list[str]:
        ca, cb = net.code_for(a, line), net.code_for(b, line)
        if not ca or not cb:
            raise ValueError(f"no station code for {a!r}/{b!r}")
        data = await client.get_path_between_stations(ca, cb)
        names = [net.resolve(p.get("StationName")) for p in data.get("Path", [])]
        out = [n for n in names if n]
        if not out:
            raise ValueError(f"empty path {a} -> {b}")
        return out

    return path
