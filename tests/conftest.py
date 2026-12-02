"""Pytest configuration and fixtures for testing."""

import asyncio
import os
import tempfile
from collections.abc import AsyncGenerator
from datetime import datetime

# Set before anything imports src.config. Tests that exercise the scored engine ask for it
# explicitly (RouteOptimizer(engine="scored")); everything else keeps the LLM-first chain and
# nothing writes to the real choice log.
os.environ.setdefault("DECISION_ENGINE", "llm")
os.environ.setdefault("USE_TRAINING_CONTEXT", "false")
# Rate limits are tested in tests/test_rate_limit.py with their own app; elsewhere they would
# only make the suite depend on how fast it runs.
os.environ.setdefault("RATE_LIMIT_ENABLED", "false")
os.environ.setdefault(
    "CHOICE_LOG_PATH", os.path.join(tempfile.gettempdir(), "commutr_test_choice_log.jsonl")
)
os.environ.setdefault(
    "CHOICE_WEIGHTS_PATH", os.path.join(tempfile.gettempdir(), "commutr_test_no_weights.json")
)

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.models.database import Base


@pytest.fixture(scope="session")
def event_loop():
    """Create an event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
async def db_session() -> AsyncGenerator[AsyncSession, None]:
    """Create a test database session.

    Uses an in-memory SQLite database for testing.
    Each test gets a fresh database.
    """
    # Create in-memory test database
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        echo=False,
    )

    # Create all tables
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    # Create session factory
    async_session_factory = async_sessionmaker(
        engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    # Provide session for test
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

    # Clean up
    await engine.dispose()


@pytest.fixture
def morning_rush_time():
    """8:00 AM on a Tuesday (morning rush hour)."""
    return datetime(2026, 1, 13, 8, 0, 0)  # Tuesday


def _make_aiosqlite_threads_daemon() -> None:
    """Let the pytest process exit even if a test leaves an aiosqlite connection open.

    aiosqlite starts one non-daemon worker thread per connection. Tests that use the app's global
    engine across several event loops leave some connections open, and the interpreter then waits
    for those threads forever at exit (it hung CI and local runs after the summary line).
    """
    import aiosqlite

    original_init = aiosqlite.Connection.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._thread.daemon = True

    aiosqlite.Connection.__init__ = init


_make_aiosqlite_threads_daemon()

pytest_plugins = ["tests.conftest_enhanced"]


def pytest_addoption(parser):
    parser.addoption(
        "--live",
        action="store_true",
        default=False,
        help="run tests marked 'live' (need a running LLM and API keys)",
    )


def pytest_collection_modifyitems(config, items):
    import pytest

    if config.getoption("--live"):
        return
    skip = pytest.mark.skip(reason="live test: pass --live to run (needs Ollama / API keys)")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _block_real_network(request, monkeypatch):
    """Fail fast if a non-live test would make a real HTTP request.

    Unit tests must mock their services. Without this, a test that forgets to mock the LLM or a
    transit API silently uses whatever is running on the developer's machine (Ollama, real keys)
    and then hangs or fails in CI. Starlette's TestClient and httpx.MockTransport are unaffected
    because they do not go through the network transports patched here.
    """
    if request.config.getoption("--live") or "live" in request.keywords:
        return

    import httpx

    def _refuse(self, request_):
        raise httpx.ConnectError(f"real network blocked in tests: {request_.url}", request=request_)

    async def _arefuse(self, request_):
        raise httpx.ConnectError(f"real network blocked in tests: {request_.url}", request=request_)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _refuse)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", _arefuse)
