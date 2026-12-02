"""Refresh (or verify) the committed WMATA station snapshot used by src/services/line_network.py.

    uv run python scripts/refresh_wmata_stations.py           # rewrite the snapshot from WMATA
    uv run python scripts/refresh_wmata_stations.py --check   # exit 1 if the snapshot has drifted

Needs a WMATA API key (WMATA_API_KEY in the environment or .env). Only the public station
list is requested.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings
from src.services.line_network import SNAPSHOT
from src.services.wmata import WMATAClient

MIN_STATIONS = 90  # WMATA lists ~100 platforms; fewer means a bad response


def normalise(raw: dict) -> list[dict]:
    """jStations payload -> snapshot station records, ordered by code."""
    out = []
    for s in raw.get("Stations", []):
        lines = [s[k] for k in ("LineCode1", "LineCode2", "LineCode3", "LineCode4") if s.get(k)]
        together = [s[k] for k in ("StationTogether1", "StationTogether2") if s.get(k)]
        out.append(
            {
                "code": s["Code"],
                "name": s["Name"],
                "lines": lines,
                "together": together,
                "lat": s["Lat"],
                "lon": s["Lon"],
            }
        )
    return sorted(out, key=lambda r: r["code"])


def diff(old: list[dict], new: list[dict]) -> list[str]:
    a, b = {s["code"]: s for s in old}, {s["code"]: s for s in new}
    msgs = [f"added {c} {b[c]['name']}" for c in sorted(b.keys() - a.keys())]
    msgs += [f"removed {c} {a[c]['name']}" for c in sorted(a.keys() - b.keys())]
    for c in sorted(a.keys() & b.keys()):
        if a[c] != b[c]:
            msgs.append(f"changed {c} {b[c]['name']}: {a[c]} -> {b[c]}")
    return msgs


async def fetch() -> list[dict]:
    if not settings.wmata_api_key:
        sys.exit("WMATA_API_KEY is not set")
    raw = await WMATAClient(api_key=settings.wmata_api_key).get_all_stations()
    stations = normalise(raw)
    if len(stations) < MIN_STATIONS:
        sys.exit(f"Refusing to use a suspiciously short station list ({len(stations)})")
    return stations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="report drift, don't write")
    args = parser.parse_args()

    current = json.loads(SNAPSHOT.read_text())
    new = asyncio.run(fetch())
    changes = diff(current["stations"], new)

    if args.check:
        if changes:
            print(f"Snapshot has drifted from WMATA ({len(changes)} change(s)):")
            print("\n".join(f"  {m}" for m in changes))
            print("Run: uv run python scripts/refresh_wmata_stations.py")
            return 1
        print(f"Snapshot matches WMATA ({len(new)} stations, snapshot dated {current['fetched']}).")
        return 0

    SNAPSHOT.write_text(
        json.dumps(
            {"source": current["source"], "fetched": date.today().isoformat(), "stations": new},
            indent=1,
        )
        + "\n"
    )
    print(f"Wrote {len(new)} stations; {len(changes)} change(s)")
    for m in changes:
        print(f"  {m}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
