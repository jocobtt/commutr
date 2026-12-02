"""Metro line network built from WMATA's station list (a committed snapshot of jStations).

Answers the questions an LLM gets wrong: which lines serve a station, and does a proposed
route (board station, lines, transfer station, alight station) actually work?

The snapshot (wmata_stations.json) is WMATA's own data, so this module is independent of
eval/metro_graph.py, the hand-maintained table the evals use as their oracle. A test
cross-checks the two, so an error in either shows up.

Platforms of one station can appear under several codes (Metro Center A01 vs C01); they are
merged by name, so lines_at("Metro Center") is the union of all platforms.
"""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

SNAPSHOT = Path(__file__).with_name("wmata_stations.json")

LINE_NAMES = {
    "RD": "Red",
    "OR": "Orange",
    "SV": "Silver",
    "BL": "Blue",
    "YL": "Yellow",
    "GR": "Green",
}

# Common spellings that are not a unique prefix of WMATA's official station name.
_ALIASES = {
    "gallery place": "Gallery Pl-Chinatown",
    "gallery place chinatown": "Gallery Pl-Chinatown",
    "gallery pl": "Gallery Pl-Chinatown",
    "courthouse": "Court House",
    "king street": "King St-Old Town",
    "king street old town": "King St-Old Town",
    "king st": "King St-Old Town",
    "largo": "Downtown Largo",
    "largo town center": "Downtown Largo",
    "reagan national airport": "Ronald Reagan Washington National Airport",
    "national airport": "Ronald Reagan Washington National Airport",
    "reagan airport": "Ronald Reagan Washington National Airport",
    "dca": "Ronald Reagan Washington National Airport",
    "dulles airport": "Washington Dulles International Airport",
    "dulles": "Washington Dulles International Airport",
    "vienna": "Vienna/Fairfax-GMU",
    "ballston": "Ballston-MU",
    "foggy bottom": "Foggy Bottom-GWU",
    "mount vernon square": "Mt Vernon Sq 7th St-Convention Center",
    "navy yard": "Navy Yard-Ballpark",
    "noma": "NoMa-Gallaudet U",
}


def _norm(name: str) -> str:
    n = str(name).lower().replace("\u2019", "'")
    n = re.sub(r"\b(metro|station|stn)\b", " ", n)
    return re.sub(r"[^a-z0-9]+", " ", n).strip()


# An input only counts as naming a station when it says so: "Vienna, VA" is a town and
# "Reston Town Center" is a shopping district, but "Vienna Metro Station" is the station.
_STATION_WORD = re.compile(r"\b(metro|station|stn)\b", re.I)


def _compact(name: str) -> str:
    return _norm(name).replace(" ", "")


def _haversine(a: tuple[float, float], b: tuple[float, float]) -> float:
    (la1, lo1), (la2, lo2) = a, b
    p = math.pi / 180
    h = (
        math.sin((la2 - la1) * p / 2) ** 2
        + math.cos(la1 * p) * math.cos(la2 * p) * math.sin((lo2 - lo1) * p / 2) ** 2
    )
    return 2 * 3958.8 * math.asin(math.sqrt(h))


class LineNetwork:
    def __init__(self, stations: list[dict]):
        self._lines: dict[str, set[str]] = {}
        self._pos: dict[str, tuple[float, float]] = {}
        self._codes: dict[str, list[tuple[str, frozenset[str]]]] = {}
        for s in stations:
            self._lines.setdefault(s["name"], set()).update(s["lines"])
            self._pos.setdefault(s["name"], (s["lat"], s["lon"]))
            self._codes.setdefault(s["name"], []).append((s["code"], frozenset(s["lines"])))
        self._by_compact = {_compact(n): n for n in self._lines}

    @property
    def stations(self) -> list[str]:
        return sorted(self._lines)

    def resolve(self, name: str | None) -> str | None:
        """Official station name for a free-text name, or None if not recognisable."""
        if not name or not str(name).strip():
            return None
        key = _compact(name)
        if key in self._by_compact:
            return self._by_compact[key]
        alias = _ALIASES.get(_norm(name))
        if alias and alias in self._lines:
            return alias
        # Unique-prefix match: "Foggy Bottom" -> "Foggy Bottom-GWU"; ambiguous prefixes resolve to None.
        hits = (
            [n for c, n in self._by_compact.items() if c.startswith(key)] if len(key) >= 4 else []
        )
        return hits[0] if len(hits) == 1 else None

    def station_coords(self, text: str | None) -> tuple[float, float] | None:
        """(lat, lon) of a station when `text` explicitly names one ("Vienna/Fairfax-GMU Metro
        Station, Vienna, VA"), else None. Beats a street geocoder, which places stations by name
        only roughly; ordinary addresses and bare place names never match."""
        if not text or not isinstance(text, str):
            return None
        head = text.split(",")[0]
        if not _STATION_WORD.search(head):
            return None
        name = self.resolve(head)
        return self._pos[name] if name else None

    def lines_at(self, name: str) -> frozenset[str]:
        resolved = self.resolve(name)
        if resolved is None:
            raise KeyError(f"unknown station {name!r}")
        return frozenset(self._lines[resolved])

    def stations_serving(self, *lines: str) -> set[str]:
        return {n for n, ls in self._lines.items() if all(x in ls for x in lines)}

    def validate_route(
        self,
        board: str | None,
        alight: str | None,
        lines: list[str],
        transfer: str | None,
    ) -> tuple[bool, str]:
        """Check a proposed metro route. `board`/`alight` may be None (then those ends are unchecked).

        Valid means: every line code exists, the first line serves the boarding station, the last
        serves the alighting station, there is at most one transfer, and the named transfer station
        serves both lines it connects.
        """
        codes = [str(x).strip().upper() for x in (lines or []) if str(x).strip()]
        if not codes:
            return False, "no lines given"
        unknown = [c for c in codes if c not in LINE_NAMES]
        if unknown:
            return False, f"unknown line code(s) {unknown}"
        if board is not None:
            b = self.resolve(board)
            if b is None:
                return False, f"unknown boarding station {board!r}"
            if codes[0] not in self._lines[b]:
                return False, f"{codes[0]} does not serve {b}"
        if alight is not None:
            a = self.resolve(alight)
            if a is None:
                return False, f"unknown alighting station {alight!r}"
            if codes[-1] not in self._lines[a]:
                return False, f"{codes[-1]} does not serve {a}"
        legs = [(x, y) for x, y in pairwise(codes) if x != y]
        if len(legs) > 1:
            return False, "more than one transfer"
        for x, y in legs:
            if not transfer:
                return False, f"changing {x}->{y} needs a transfer station"
            t = self.resolve(transfer)
            if t is None:
                return False, f"unknown transfer station {transfer!r}"
            if not {x, y} <= self._lines[t]:
                return False, f"{t} does not connect {x} and {y}"
        return True, "ok"

    def best_route(self, board: str, alight: str) -> dict | None:
        """A valid direct or one-transfer route, or None. Among transfer stations prefers the one
        adding the least detour (straight-line miles board -> transfer -> alight)."""
        b, a = self.resolve(board), self.resolve(alight)
        if b is None or a is None or b == a:
            return None
        bl, al = self._lines[b], self._lines[a]
        shared = sorted(bl & al)
        if shared:
            return {
                "board_station": b,
                "alight_station": a,
                "lines": [shared[0]],
                "transfer_station": None,
            }
        best: tuple[float, dict] | None = None
        for x in sorted(bl):
            for y in sorted(al):
                for t in self.stations_serving(x, y) - {b, a}:
                    detour = _haversine(self._pos[b], self._pos[t]) + _haversine(
                        self._pos[t], self._pos[a]
                    )
                    if best is None or detour < best[0]:
                        best = (
                            detour,
                            {
                                "board_station": b,
                                "alight_station": a,
                                "lines": [x, y],
                                "transfer_station": t,
                            },
                        )
        return best[1] if best else None

    def code_for(self, name: str, line: str | None = None) -> str | None:
        """WMATA station code; for multi-platform stations, the platform serving `line` if given."""
        n = self.resolve(name)
        if n is None:
            return None
        for code, ls in self._codes[n]:
            if line is None or line in ls:
                return code
        return self._codes[n][0][0]

    def nearest_stations(self, coords: tuple[float, float], k: int = 3) -> list[tuple[str, float]]:
        """The k closest stations as (name, straight-line miles), nearest first."""
        ranked = sorted((_haversine(coords, pos), n) for n, pos in self._pos.items())
        return [(n, round(d, 2)) for d, n in ranked[:k]]

    def _access_options(
        self, coords: tuple[float, float], mode: str, k: int
    ) -> list[tuple[str, float, float, str]]:
        """Stations a traveller at `coords` could realistically use, as (name, road miles, minutes, mode).

        The nearest station sets the mode: if one is within range on foot (1.25 road miles) or by bike
        (4 road miles, when mode == "bike"), only stations within that range are offered, so a planner
        never drives past a station you can walk to. If none is, the k nearest are offered by
        "drive_or_bus" (6 min + 3 min per road mile). Road distance = 1.3 x straight line.
        """
        near = [(n, d * 1.3) for n, d in self.nearest_stations(coords, k)]
        reach, speed, label = (4.0, 10.0, "bike") if mode == "bike" else (1.25, 3.0, "walk")
        if near and near[0][1] <= reach:
            return [(n, r, r / speed * 60, label) for n, r in near if r <= reach]
        return [(n, r, 6 + 3.0 * r, "drive_or_bus") for n, r in near]

    def plan_trip(
        self,
        origin_coords: tuple[float, float],
        dest_coords: tuple[float, float],
        *,
        k: int = 3,
        access: str = "walk",
    ) -> dict | None:
        """Best door-to-door metro plan between two points.

        Every candidate is a valid direct or one-transfer route (best_route). Times are straight-line
        ESTIMATES (rail ~2.3 min/mile + 4 min dwell + 5 min per transfer) used to rank candidates;
        callers should replace the ride time with WMATA's if they can. `access` is "walk" or "bike"
        for getting to the origin station (see _access_options); the egress end is on foot or
        "drive_or_bus". Returns None if no station pair is connected.
        """
        best: tuple[float, dict] | None = None
        for b, in_miles, access_min, in_mode in self._access_options(origin_coords, access, k):
            for a, out_miles, egress_min, out_mode in self._access_options(dest_coords, "walk", k):
                if a == b:
                    continue
                r = self.best_route(b, a)
                if r is None:
                    continue
                stops = [self._pos[b]]
                if r["transfer_station"]:
                    stops.append(self._pos[r["transfer_station"]])
                stops.append(self._pos[a])
                leg_miles = [_haversine(x, y) for x, y in pairwise(stops)]
                ride_miles = sum(leg_miles)
                ride = ride_miles * 2.3 + 4 + 5 * (len(r["lines"]) - 1)
                total = access_min + ride + egress_min
                if best is None or total < best[0]:
                    best = (
                        total,
                        {
                            **r,
                            "ride_leg_miles": [round(x, 2) for x in leg_miles],
                            "access_mode": in_mode,
                            "egress_mode": out_mode,
                            "access_miles": round(in_miles, 2),
                            "egress_miles": round(out_miles, 2),
                            "estimated_access_minutes": round(access_min),
                            "estimated_ride_minutes": round(ride),
                            "estimated_egress_minutes": round(egress_min),
                            "estimated_total_minutes": round(total),
                        },
                    )
        return best[1] if best else None

    def map_reference(self) -> str:
        """Compact authoritative line -> stations table for LLM prompts."""
        out = ["METRO MAP (authoritative: a line serves ONLY the stations listed under it):"]
        for code, name in LINE_NAMES.items():
            members = sorted(n for n, ls in self._lines.items() if code in ls)
            out.append(f"- {name} ({code}): " + "; ".join(members))
        hubs = sorted((n, sorted(ls)) for n, ls in self._lines.items() if len(ls) > 1)
        out.append(
            "- Stations where you can change lines: "
            + "; ".join(f"{n} [{','.join(ls)}]" for n, ls in hubs)
        )
        out.append(
            "RULES: use the station names exactly as written above. To change lines, transfer at a station "
            "that appears under BOTH lines. At most one transfer. Never name a line at a station that is not "
            "listed under it (for example the Silver Line does not serve Pentagon City: go Blue to Rosslyn, "
            "then Silver)."
        )
        return "\n".join(out)


def describe_plan(plan: dict) -> str:
    """One line for a metro plan: 'Orange Line from A to B, then Silver Line to C (change at B)'."""
    lines, board = plan["lines"], plan["board_station"]
    transfer, alight = plan.get("transfer_station"), plan["alight_station"]
    first = f"{LINE_NAMES[lines[0]]} Line from {board} to {transfer or alight}"
    if len(lines) > 1 and transfer:
        return f"{first}, then {LINE_NAMES[lines[-1]]} Line to {alight} (change at {transfer})"
    return first


@lru_cache(maxsize=1)
def get_network() -> LineNetwork:
    data = json.loads(SNAPSHOT.read_text())
    return LineNetwork(data["stations"])
