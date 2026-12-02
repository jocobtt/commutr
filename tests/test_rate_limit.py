"""Rate limiting: the tiered dependency and how it is wired into the real app."""

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from src.config import settings
from src.middleware.rate_limiter import rate_limit


@pytest.fixture
def limits_on(monkeypatch):
    """The suite runs with limits off (conftest); these tests turn them on."""
    monkeypatch.setattr(settings, "rate_limit_enabled", True)


def _app(spec: str, scope: str) -> TestClient:
    app = FastAPI()

    @app.get("/ping", dependencies=[Depends(rate_limit(spec, scope))])
    async def ping():
        return {"ok": True}

    @app.get("/other", dependencies=[Depends(rate_limit(spec, scope))])
    async def other():
        return {"ok": True}

    return TestClient(app)


def test_allows_up_to_the_limit_then_429_with_retry_after(limits_on):
    client = _app("3/minute", "t-basic")

    assert [client.get("/ping").status_code for _ in range(3)] == [200, 200, 200]

    blocked = client.get("/ping")
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1
    assert "3/minute" in blocked.json()["detail"]


def test_endpoints_in_the_same_scope_share_one_budget(limits_on):
    client = _app("2/minute", "t-shared")

    assert client.get("/ping").status_code == 200
    assert client.get("/other").status_code == 200
    assert client.get("/ping").status_code == 429
    assert client.get("/other").status_code == 429


def test_scopes_are_independent(limits_on):
    a = _app("1/minute", "t-scope-a")
    b = _app("1/minute", "t-scope-b")

    assert a.get("/ping").status_code == 200
    assert a.get("/ping").status_code == 429
    assert b.get("/ping").status_code == 200


def test_disabled_never_blocks():
    # conftest sets RATE_LIMIT_ENABLED=false for the suite
    client = _app("1/minute", "t-disabled")

    assert all(client.get("/ping").status_code == 200 for _ in range(5))


def test_bad_limit_spec_fails_at_startup_not_on_first_request():
    with pytest.raises(ValueError):
        rate_limit("ten per minute", "t-bad")


def test_real_app_admin_tier_is_wired(limits_on):
    """The cache admin endpoints sit behind the shared 'admin' budget."""
    from src.main import app

    client = TestClient(app)
    codes = [client.get("/api/v1/cache/stats").status_code for _ in range(12)]

    assert 429 in codes
    assert codes.index(429) == 10  # settings.rate_limit_admin is 10/minute
    assert client.post("/api/v1/cache/clear-all").status_code == 429  # same tier, same budget
