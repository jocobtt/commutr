"""Ground truth for DC Metro line connectivity, used by the evals as an independent checker.

Deliberately small: only stations that eval scenarios use, plus the transfer hubs between them.
Line sets come from WMATA's rail map; spot-checked against wmata.com / Wikipedia on 2026-11-15:
  - L'Enfant Plaza serves Yellow, Green, Blue, Orange and Silver (the only five-line station)
  - Pentagon City and Crystal City serve Blue and Yellow
  - Rosslyn is the west end of the shared Blue/Orange/Silver segment
  - Reston Town Center and Wiehle-Reston East are Silver Line only
Extend STATIONS before adding scenarios that use new stations; unknown stations fail loudly.

NOTE: Yellow -> Silver is NOT impossible. The lines meet at L'Enfant Plaza, so a Yellow rider
can reach the Silver Line with one transfer. What is impossible is riding Yellow *directly*
to a Silver-only station. `is_valid_route` encodes exactly that distinction.
"""

from __future__ import annotations

from itertools import pairwise

STATIONS: dict[str, frozenset[str]] = {
    # Blue + Yellow (south of the river)
    "Pentagon City": frozenset({"BL", "YL"}),
    "Crystal City": frozenset({"BL", "YL"}),
    "Pentagon": frozenset({"BL", "YL"}),
    "Reagan National Airport": frozenset({"BL", "YL"}),
    "Huntington": frozenset({"YL"}),
    "Franconia-Springfield": frozenset({"BL"}),
    "Arlington Cemetery": frozenset({"BL"}),
    # Shared Blue/Orange/Silver core
    "Rosslyn": frozenset({"BL", "OR", "SV"}),
    "Foggy Bottom": frozenset({"BL", "OR", "SV"}),
    "Farragut West": frozenset({"BL", "OR", "SV"}),
    "Metro Center": frozenset({"BL", "OR", "SV", "RD"}),
    "Smithsonian": frozenset({"BL", "OR", "SV"}),
    "L'Enfant Plaza": frozenset({"BL", "OR", "SV", "GR", "YL"}),
    # Orange + Silver (Arlington corridor)
    "Courthouse": frozenset({"OR", "SV"}),
    "Clarendon": frozenset({"OR", "SV"}),
    "Ballston": frozenset({"OR", "SV"}),
    "East Falls Church": frozenset({"OR", "SV"}),
    "Vienna": frozenset({"OR"}),
    # Silver only
    "Wiehle-Reston East": frozenset({"SV"}),
    "Reston Town Center": frozenset({"SV"}),
    "Herndon": frozenset({"SV"}),
    # Red / Green / Yellow downtown
    "Union Station": frozenset({"RD"}),
    "Gallery Place": frozenset({"RD", "GR", "YL"}),
    "Shady Grove": frozenset({"RD"}),
    "King Street-Old Town": frozenset({"BL", "YL"}),
    "Largo Town Center": frozenset({"BL", "SV"}),
}

# Spellings the model (or WMATA) uses for the same station.
ALIASES = {
    "gallery place-chinatown": "Gallery Place",
    "gallery pl-chinatown": "Gallery Place",
    "court house": "Courthouse",
    "king st-old town": "King Street-Old Town",
    "king street": "King Street-Old Town",
    "ballston-mu": "Ballston",
    "ballston-mu station": "Ballston",
    "mcpherson square": "McPherson Square",
    "l'enfant plaza station": "L'Enfant Plaza",
    "lenfant plaza": "L'Enfant Plaza",
    "rosslyn station": "Rosslyn",
    "metro center station": "Metro Center",
    # WMATA's official spellings (what the production prompt's station list uses)
    "foggy bottom-gwu": "Foggy Bottom",
    "vienna/fairfax-gmu": "Vienna",
    "downtown largo": "Largo Town Center",
    "ronald reagan washington national airport": "Reagan National Airport",
}


def canon(name: str | None) -> str | None:
    """Canonical station name, or None if unrecognised."""
    if not name:
        return None
    n = str(name).strip().replace("\u2019", "'")
    for k in STATIONS:
        if k.lower() == n.lower():
            return k
    return ALIASES.get(n.lower())


LINE_NAMES = {
    "BL": "blue",
    "OR": "orange",
    "SV": "silver",
    "RD": "red",
    "GR": "green",
    "YL": "yellow",
}


def lines_at(station: str) -> frozenset[str]:
    if station not in STATIONS:
        raise KeyError(f"unknown station {station!r}: add it to metro_graph.STATIONS first")
    return STATIONS[station]


def transfer_stations(line_a: str, line_b: str) -> set[str]:
    """Stations where a rider can change between two lines."""
    return {s for s, ls in STATIONS.items() if line_a in ls and line_b in ls}


def reachable(origin: str, dest: str) -> bool:
    """True if some single-transfer (or direct) metro trip exists between the stations."""
    o, d = lines_at(origin), lines_at(dest)
    if o & d:
        return True
    return any(transfer_stations(a, b) for a in o for b in d)


def valid_transfer_stations(origin: str, dest: str) -> set[str]:
    """Every station where a one-transfer trip origin -> dest could change lines."""
    o, d = lines_at(origin), lines_at(dest)
    out: set[str] = set()
    for a in o:
        for b in d:
            if a != b:
                out |= transfer_stations(a, b)
    return out - {origin, dest}


def is_valid_route(
    origin: str, dest: str, lines: list[str], transfer: str | None
) -> tuple[bool, str]:
    """Check a proposed metro route: boarding line at origin, alighting line at dest, and a
    real shared station between consecutive lines. Returns (ok, reason)."""
    lines = [str(x).upper() for x in lines if x]
    if not lines:
        return False, "no lines given"
    unknown = [x for x in lines if x not in LINE_NAMES]
    if unknown:
        return False, f"unknown line code(s) {unknown}"
    if lines[0] not in lines_at(origin):
        return False, f"{lines[0]} does not serve {origin}"
    if lines[-1] not in lines_at(dest):
        return False, f"{lines[-1]} does not serve {dest}"
    legs = [(a, b) for a, b in pairwise(lines) if a != b]
    if len(legs) > 1:
        return False, "more than one transfer"
    for a, b in legs:
        if not transfer:
            return False, f"transfer {a}->{b} given no transfer station"
        t = canon(transfer)
        if t is None:
            return False, f"unknown transfer station {transfer!r}"
        if not ({a, b} <= STATIONS[t]):
            return False, f"{transfer} does not connect {a} and {b}"
    return True, "ok"
