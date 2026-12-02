"""Tests for CommutePatternsService."""

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.database import RouteHistory
from src.services.commute_patterns import CommutePatternsService

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
async def sample_route_history(db_session: AsyncSession):
    """Create 14 days of varied route history for pattern testing."""
    base = datetime.now(UTC)
    routes = []
    for i in range(14):
        day = base - timedelta(days=i)
        weather = "rain" if i % 3 == 0 else "clear"
        route_type = "metro" if i % 2 == 0 else "bike+metro"
        actual = 48 if weather == "rain" else 43
        routes.append(
            RouteHistory(
                origin="South Arlington, VA",
                destination="Reston, VA",
                route_type=route_type,
                duration_predicted=45,
                duration_actual=actual,
                weather_condition=weather,
                date=day,
                user_rating=4 if route_type == "metro" else 3,
            )
        )
    for r in routes:
        db_session.add(r)
    await db_session.flush()
    return routes


# =============================================================================
# Tests: get_day_of_week_patterns
# =============================================================================


@pytest.mark.asyncio
async def test_get_day_of_week_patterns_returns_list(db_session, sample_route_history):
    patterns = await CommutePatternsService.get_day_of_week_patterns(db_session, days=30)
    assert isinstance(patterns, list)
    assert len(patterns) <= 7


@pytest.mark.asyncio
async def test_get_day_of_week_patterns_has_valid_fields(db_session, sample_route_history):
    patterns = await CommutePatternsService.get_day_of_week_patterns(db_session, days=30)
    if patterns:
        p = patterns[0]
        assert p.count > 0
        assert p.avg_actual_minutes > 0
        assert p.avg_predicted_minutes > 0
        assert 0 <= p.day_index <= 6
        assert p.day_name in [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday",
        ]


@pytest.mark.asyncio
async def test_get_day_of_week_patterns_empty_db(db_session):
    patterns = await CommutePatternsService.get_day_of_week_patterns(db_session, days=30)
    assert patterns == []


# =============================================================================
# Tests: get_weather_impact_patterns
# =============================================================================


@pytest.mark.asyncio
async def test_get_weather_impact_patterns_includes_conditions(db_session, sample_route_history):
    patterns = await CommutePatternsService.get_weather_impact_patterns(db_session, days=30)
    conditions = {p.weather_condition for p in patterns}
    assert "rain" in conditions
    assert "clear" in conditions


@pytest.mark.asyncio
async def test_rain_has_higher_avg_than_clear(db_session, sample_route_history):
    patterns = await CommutePatternsService.get_weather_impact_patterns(db_session, days=30)
    rain = next(p for p in patterns if p.weather_condition == "rain")
    clear = next(p for p in patterns if p.weather_condition == "clear")
    # Rain routes have actual=48, clear routes have actual=43
    assert rain.avg_actual_minutes > clear.avg_actual_minutes


@pytest.mark.asyncio
async def test_get_weather_impact_patterns_delay_probability(db_session, sample_route_history):
    patterns = await CommutePatternsService.get_weather_impact_patterns(db_session, days=30)
    for p in patterns:
        assert 0.0 <= p.delay_probability <= 1.0


@pytest.mark.asyncio
async def test_get_weather_impact_patterns_empty_db(db_session):
    patterns = await CommutePatternsService.get_weather_impact_patterns(db_session, days=30)
    assert patterns == []


# =============================================================================
# Tests: get_route_type_accuracy
# =============================================================================


@pytest.mark.asyncio
async def test_get_route_type_accuracy_metro(db_session, sample_route_history):
    accuracy = await CommutePatternsService.get_route_type_accuracy(
        db_session, route_type="metro", days=30
    )
    assert accuracy is not None
    assert accuracy.route_type == "metro"
    assert accuracy.count > 0
    assert 0.0 <= accuracy.on_time_pct <= 100.0


@pytest.mark.asyncio
async def test_get_route_type_accuracy_no_data(db_session, sample_route_history):
    # "drive" type not in fixture
    accuracy = await CommutePatternsService.get_route_type_accuracy(
        db_session, route_type="drive", days=30
    )
    assert accuracy is None


@pytest.mark.asyncio
async def test_get_route_type_accuracy_empty_db(db_session):
    accuracy = await CommutePatternsService.get_route_type_accuracy(
        db_session, route_type="metro", days=30
    )
    assert accuracy is None


# =============================================================================
# Tests: get_prediction_drift
# =============================================================================


@pytest.mark.asyncio
async def test_get_prediction_drift_returns_valid_trend(db_session, sample_route_history):
    drift = await CommutePatternsService.get_prediction_drift(db_session, days=14)
    assert drift.trend in ("improving", "degrading", "stable")
    assert drift.data_points >= 0


@pytest.mark.asyncio
async def test_get_prediction_drift_empty_db_is_stable(db_session):
    drift = await CommutePatternsService.get_prediction_drift(db_session, days=14)
    assert drift.trend == "stable"
    assert drift.data_points == 0


# =============================================================================
# Tests: get_relevant_context
# =============================================================================


@pytest.mark.asyncio
async def test_get_relevant_context_returns_string(db_session, sample_route_history):
    ctx = await CommutePatternsService.get_relevant_context(
        db_session,
        day_of_week="Monday",
        weather="rain",
        time_of_day="morning_rush",
    )
    assert isinstance(ctx, str)


@pytest.mark.asyncio
async def test_get_relevant_context_empty_db_returns_empty_string(db_session):
    ctx = await CommutePatternsService.get_relevant_context(
        db_session,
        day_of_week="Monday",
        weather=None,
        time_of_day="off_peak",
    )
    assert ctx == ""
