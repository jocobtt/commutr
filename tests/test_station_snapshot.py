"""Offline integrity checks on the committed WMATA snapshot (the live drift check is a scheduled workflow)."""

import json

from scripts.refresh_wmata_stations import diff, normalise
from src.services.line_network import LINE_NAMES, SNAPSHOT, get_network


def _snapshot():
    return json.loads(SNAPSHOT.read_text())


def test_snapshot_is_well_formed():
    data = _snapshot()
    stations = data["stations"]
    assert len(stations) >= 90
    assert data["fetched"]
    codes = [s["code"] for s in stations]
    assert len(codes) == len(set(codes))
    for s in stations:
        assert s["lines"], s
        assert set(s["lines"]) <= set(LINE_NAMES), s
        assert 38.5 < s["lat"] < 39.5 and -77.8 < s["lon"] < -76.7, s


def test_every_line_has_stations_and_hubs_connect():
    net = get_network()
    for code in LINE_NAMES:
        assert net.stations_serving(code), code
    assert {"BL", "OR", "SV"} <= net.lines_at("Rosslyn")


def test_normalise_matches_snapshot_shape():
    raw = {
        "Stations": [
            {
                "Code": "A01",
                "Name": "Metro Center",
                "LineCode1": "RD",
                "LineCode2": None,
                "StationTogether1": "C01",
                "StationTogether2": "",
                "Lat": 1.0,
                "Lon": 2.0,
            }
        ]
    }
    assert normalise(raw) == [
        {
            "code": "A01",
            "name": "Metro Center",
            "lines": ["RD"],
            "together": ["C01"],
            "lat": 1.0,
            "lon": 2.0,
        }
    ]


def test_diff_reports_added_removed_changed():
    a = [{"code": "A", "name": "X", "lines": ["RD"]}, {"code": "B", "name": "Y", "lines": ["RD"]}]
    b = [
        {"code": "A", "name": "X", "lines": ["RD", "OR"]},
        {"code": "C", "name": "Z", "lines": ["SV"]},
    ]
    msgs = diff(a, b)
    assert any(m.startswith("added C") for m in msgs)
    assert any(m.startswith("removed B") for m in msgs)
    assert any(m.startswith("changed A") for m in msgs)
    assert diff(a, a) == []
