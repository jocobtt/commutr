"""Tests for /api/v1/routes, /api/v1/status, and /api/v1/disruptions endpoints."""

from datetime import datetime
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from src.main import app

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

ROUTE_RESULT = {
    "recommended_route": {
        "id": "route-001",
        "duration_minutes": 45,
        "mode": "metro",
        "name": "Metro Silver Line",
        "segments": [
            {
                "mode": "walk",
                "duration_minutes": 10,
                "distance_miles": 0.5,
                "description": "Walk to Pentagon City Metro",
            },
            {
                "mode": "metro",
                "line": "Silver Line",
                "duration_minutes": 35,
                "from_station": "Pentagon City",
                "to_station": "Wiehle-Reston East",
                "next_departure_minutes": 5,
            },
        ],
    },
    "llm_analysis": {"reasoning": "Metro is best given no delays", "confidence": "high"},
    "method": "agentic_llm",
    "agentic": True,
    "generated_at": datetime.now().isoformat(),
}


@pytest.fixture
async def client():
    """AsyncClient with all startup side-effects mocked out."""
    with (
        patch("src.services.cache.cache_service.connect", new_callable=AsyncMock),
        patch("src.services.cache.cache_service.disconnect", new_callable=AsyncMock),
        patch("src.services.database.init_db", new_callable=AsyncMock),
        patch("src.services.database.close_db", new_callable=AsyncMock),
        patch("src.services.scheduler.commute_scheduler.start"),
        patch("src.services.scheduler.commute_scheduler.stop"),
        patch(
            "src.services.llm_agent.agentic_llm.health_check",
            new_callable=AsyncMock,
            return_value=False,
        ),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            yield ac


# ---------------------------------------------------------------------------
# POST /api/v1/routes
# ---------------------------------------------------------------------------


class TestCalculateRoutes:
    @pytest.mark.asyncio
    async def test_success_returns_route(self, client):
        with patch(
            "src.routing.optimizer.route_optimizer.get_optimal_route",
            new_callable=AsyncMock,
            return_value=ROUTE_RESULT,
        ):
            resp = await client.post(
                "/api/v1/routes",
                json={"origin": "South Arlington, VA", "destination": "Reston, VA"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert "routes" in data
        assert len(data["routes"]) >= 1
        assert data["origin"] == "South Arlington, VA"
        assert data["destination"] == "Reston, VA"

    @pytest.mark.asyncio
    async def test_route_has_expected_fields(self, client):
        with patch(
            "src.routing.optimizer.route_optimizer.get_optimal_route",
            new_callable=AsyncMock,
            return_value=ROUTE_RESULT,
        ):
            resp = await client.post(
                "/api/v1/routes",
                json={"origin": "Pentagon City, VA", "destination": "Reston, VA"},
            )

        route = resp.json()["routes"][0]
        assert "id" in route
        assert "duration_minutes" in route
        assert "segments" in route

    @pytest.mark.asyncio
    async def test_missing_origin_returns_422(self, client):
        resp = await client.post("/api/v1/routes", json={"destination": "Reston, VA"})
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_missing_destination_returns_422(self, client):
        resp = await client.post("/api/v1/routes", json={"origin": "South Arlington, VA"})
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_optimizer_error_returns_500(self, client):
        with patch(
            "src.routing.optimizer.route_optimizer.get_optimal_route",
            new_callable=AsyncMock,
            side_effect=RuntimeError("optimizer unavailable"),
        ):
            resp = await client.post(
                "/api/v1/routes",
                json={"origin": "South Arlington, VA", "destination": "Reston, VA"},
            )

        assert resp.status_code == 500
        assert "detail" in resp.json()

    @pytest.mark.asyncio
    async def test_with_preferences(self, client):
        with patch(
            "src.routing.optimizer.route_optimizer.get_optimal_route",
            new_callable=AsyncMock,
            return_value=ROUTE_RESULT,
        ) as mock_opt:
            resp = await client.post(
                "/api/v1/routes",
                json={
                    "origin": "South Arlington, VA",
                    "destination": "Reston, VA",
                    "preferences": {"avoid_buses": True, "prefer_bike": False},
                },
            )

        assert resp.status_code == 200
        mock_opt.assert_called_once()
        _, kwargs = mock_opt.call_args
        assert kwargs["preferences"]["avoid_buses"] is True


# ---------------------------------------------------------------------------
# GET /api/v1/routes/{route_id}
# ---------------------------------------------------------------------------


class TestGetRoute:
    @pytest.mark.asyncio
    async def test_not_found_returns_404(self, client):
        with (
            patch(
                "src.services.cache.cache_service.get",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "src.services.database.get_route_recommendation",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            resp = await client.get("/api/v1/routes/nonexistent-id")

        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_cached_route_returned(self, client):
        import json

        cached_payload = json.dumps(
            {
                "duration_minutes": 42,
                "segments": [{"mode": "metro", "duration_minutes": 35, "description": "Metro"}],
            }
        )
        with patch(
            "src.services.cache.cache_service.get",
            new_callable=AsyncMock,
            return_value=cached_payload,
        ):
            resp = await client.get("/api/v1/routes/cached-route-id")

        assert resp.status_code == 200
        assert resp.json()["duration_minutes"] == 42


# ---------------------------------------------------------------------------
# GET /api/v1/status
# ---------------------------------------------------------------------------


class TestSystemStatus:
    @pytest.mark.asyncio
    async def test_status_when_all_healthy(self, client):
        mock_incidents = {"Incidents": []}
        with (
            patch(
                "src.services.wmata.wmata_client.get_rail_incidents",
                new_callable=AsyncMock,
                return_value=mock_incidents,
            ),
            patch(
                "src.services.weather.weather_client.health_check",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch(
                "src.services.cache.cache_service.get",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            resp = await client.get("/api/v1/status")

        assert resp.status_code == 200
        data = resp.json()
        assert data["wmata_status"] == "connected"
        assert data["weather_status"] == "connected"

    @pytest.mark.asyncio
    async def test_status_when_wmata_down(self, client):
        import httpx as _httpx

        with (
            patch(
                "src.services.wmata.wmata_client.get_rail_incidents",
                new_callable=AsyncMock,
                side_effect=_httpx.HTTPError("connection refused"),
            ),
            patch(
                "src.services.weather.weather_client.health_check",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch(
                "src.services.cache.cache_service.get",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            resp = await client.get("/api/v1/status")

        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "degraded"


# ---------------------------------------------------------------------------
# GET /api/v1/disruptions
# ---------------------------------------------------------------------------


class TestGetDisruptions:
    @pytest.mark.asyncio
    async def test_returns_empty_list_when_no_incidents(self, client):
        with patch(
            "src.services.wmata.wmata_client.get_rail_incidents",
            new_callable=AsyncMock,
            return_value={"Incidents": []},
        ):
            resp = await client.get("/api/v1/disruptions")

        assert resp.status_code == 200
        assert resp.json()["disruptions"] == []

    @pytest.mark.asyncio
    async def test_returns_disruptions_from_wmata(self, client):
        incidents = {
            "Incidents": [
                {
                    "IncidentID": "INC001",
                    "IncidentType": "Alert",
                    "Description": "Silver Line delays due to signal problems",
                    "LinesAffected": "SV;",
                }
            ]
        }
        with patch(
            "src.services.wmata.wmata_client.get_rail_incidents",
            new_callable=AsyncMock,
            return_value=incidents,
        ):
            resp = await client.get("/api/v1/disruptions")

        assert resp.status_code == 200
        data = resp.json()
        assert len(data["disruptions"]) == 1
        assert data["disruptions"][0]["id"] == "INC001"
        assert "Silver Line" in data["disruptions"][0]["description"]

    @pytest.mark.asyncio
    async def test_returns_empty_list_when_wmata_unavailable(self, client):
        import httpx as _httpx

        with patch(
            "src.services.wmata.wmata_client.get_rail_incidents",
            new_callable=AsyncMock,
            side_effect=_httpx.HTTPError("service unavailable"),
        ):
            resp = await client.get("/api/v1/disruptions")

        assert resp.status_code == 200
        assert resp.json()["disruptions"] == []
