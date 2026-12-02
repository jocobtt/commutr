"""API: the recommendation carries its decision, and the actual choice can be recorded."""

from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from src.config import settings
from src.main import app
from src.routing.choice_model import load_observations, log_decision
from src.routing.scoring import Candidate, Context, choose

client = TestClient(app)


@pytest.fixture
def log(tmp_path, monkeypatch):
    path = tmp_path / "log.jsonl"
    monkeypatch.setattr(settings, "choice_log_path", str(path))
    return path


def _decision():
    return choose(
        [Candidate("metro", 50, 6.75, 1, 17), Candidate("drive", 30, 10.0, free_flow_minutes=25)],
        Context(preferred_modes=()),
    )


def test_actual_choice_is_recorded(log):
    did = log_decision(_decision(), log)
    r = client.post(f"/api/v1/decisions/{did}/actual", json={"mode": "drive"})
    assert r.status_code == 204
    assert len(load_observations(log)) == 1


def test_unknown_decision_id_is_404(log):
    assert client.post("/api/v1/decisions/nope/actual", json={"mode": "drive"}).status_code == 404


def test_invalid_mode_is_rejected(log):
    did = log_decision(_decision(), log)
    assert (
        client.post(f"/api/v1/decisions/{did}/actual", json={"mode": "teleport"}).status_code == 422
    )


def test_routes_response_includes_the_decision(monkeypatch):
    from src.routing.optimizer import route_optimizer

    d = _decision()
    monkeypatch.setattr(
        route_optimizer,
        "get_optimal_route",
        AsyncMock(
            return_value={
                "recommended_route": {"id": "drive_live", "duration_minutes": 30, "segments": []},
                "decision": d.as_dict(),
                "decision_id": "abc123",
                "reasoning": d.explanation,
                "method": "scored",
            }
        ),
    )
    r = client.post("/api/v1/routes", json={"origin": "A", "destination": "B"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["method"] == "scored"
    assert body["decision"]["decision_id"] == "abc123"
    assert body["decision"]["chosen"] == d.chosen.mode
    assert [o["mode"] for o in body["decision"]["ranked"]] == [s.mode for s in d.ranked]
    assert body["routes"][0]["score"] == round(d.confidence * 100)
    assert body["routes"][0]["weather_impact"]
