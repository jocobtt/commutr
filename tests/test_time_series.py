"""Tests for TimeSeriesAnalyticsService."""

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.database import RouteHistory
from src.services.time_series import TimeSeriesAnalyticsService, _ols, _percentile

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
async def thirty_day_trend(db_session: AsyncSession):
    """30 days of route data with a mild upward trend.

    Recent commutes (smaller i = more recent) are slightly longer.
    i=0 (today) = 48 min, i=29 (oldest) = 45 min.
    """
    base = datetime.now(UTC)
    for i in range(30):
        day = base - timedelta(days=i)
        # Slight upward trend as days age: duration increases with age
        actual = 45 + (i // 5)
        db_session.add(
            RouteHistory(
                origin="Home",
                destination="Work",
                route_type="metro",
                duration_predicted=45,
                duration_actual=actual,
                date=day,
                weather_condition="clear",
            )
        )
    await db_session.flush()


# =============================================================================
# Unit tests for helper functions
# =============================================================================


def test_percentile_basic():
    data = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert _percentile(data, 0) == 1.0
    assert _percentile(data, 100) == 5.0
    assert _percentile(data, 50) == 3.0


def test_percentile_p75():
    data = list(range(1, 101))  # 1..100
    assert abs(_percentile(data, 75) - 75.0) < 1.0


def test_percentile_empty():
    assert _percentile([], 50) == 0.0


def test_ols_perfect_line():
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    y = [2.0, 4.0, 6.0, 8.0, 10.0]  # y = 2x + 2
    slope, intercept = _ols(x, y)
    assert abs(slope - 2.0) < 0.001
    assert abs(intercept - 2.0) < 0.001


def test_ols_flat_line():
    x = [0.0, 1.0, 2.0]
    y = [5.0, 5.0, 5.0]
    slope, _ = _ols(x, y)
    assert abs(slope) < 0.001


# =============================================================================
# Tests: get_rolling_stats
# =============================================================================


@pytest.mark.asyncio
async def test_rolling_stats_7_day(db_session, thirty_day_trend):
    stats = await TimeSeriesAnalyticsService.get_rolling_stats(db_session, window_days=7)
    assert stats.count > 0
    assert stats.mean_minutes > 0
    assert stats.window_days == 7
    assert stats.std_dev_minutes >= 0


@pytest.mark.asyncio
async def test_rolling_stats_percentile_ordering(db_session, thirty_day_trend):
    stats = await TimeSeriesAnalyticsService.get_rolling_stats(db_session, window_days=30)
    assert stats.p75_minutes >= stats.median_minutes
    assert stats.p95_minutes >= stats.p75_minutes
    assert stats.max_minutes >= stats.p95_minutes


@pytest.mark.asyncio
async def test_rolling_stats_empty_db(db_session):
    stats = await TimeSeriesAnalyticsService.get_rolling_stats(db_session, window_days=30)
    assert stats.count == 0
    assert stats.mean_minutes == 0.0


# =============================================================================
# Tests: detect_anomaly
# =============================================================================


@pytest.mark.asyncio
async def test_detect_anomaly_normal_value(db_session, thirty_day_trend):
    # Average is ~46-47 min; 46 should be normal
    result = await TimeSeriesAnalyticsService.detect_anomaly(db_session, duration_minutes=46.0)
    assert result.severity in ("normal", "mild")
    assert result.z_score is not None


@pytest.mark.asyncio
async def test_detect_anomaly_outlier_high(db_session, thirty_day_trend):
    # 80 min is far above average ~46 min
    result = await TimeSeriesAnalyticsService.detect_anomaly(db_session, duration_minutes=80.0)
    assert result.is_anomaly
    assert result.z_score > 0
    assert result.severity in ("mild", "significant")


@pytest.mark.asyncio
async def test_detect_anomaly_empty_db_is_not_anomaly(db_session):
    result = await TimeSeriesAnalyticsService.detect_anomaly(db_session, duration_minutes=45.0)
    assert not result.is_anomaly
    assert result.severity == "normal"


# =============================================================================
# Tests: detect_trend
# =============================================================================


@pytest.mark.asyncio
async def test_detect_trend_returns_direction(db_session, thirty_day_trend):
    trend = await TimeSeriesAnalyticsService.detect_trend(db_session, window_days=30)
    assert trend.direction in ("increasing", "decreasing", "stable")
    assert trend.data_points > 0


@pytest.mark.asyncio
async def test_detect_trend_confidence_levels(db_session, thirty_day_trend):
    trend = await TimeSeriesAnalyticsService.detect_trend(db_session, window_days=30)
    assert trend.confidence in ("high", "medium", "low")
    # 30 data points → high confidence
    assert trend.confidence == "high"


@pytest.mark.asyncio
async def test_detect_trend_empty_db_is_stable(db_session):
    trend = await TimeSeriesAnalyticsService.detect_trend(db_session, window_days=14)
    assert trend.direction == "stable"
    assert trend.data_points == 0


# =============================================================================
# Tests: forecast_next_commute
# =============================================================================


@pytest.mark.asyncio
async def test_forecast_bounds_ordering(db_session, thirty_day_trend):
    forecast = await TimeSeriesAnalyticsService.forecast_next_commute(db_session, "Monday")
    assert forecast.lower_bound < forecast.expected_minutes < forecast.upper_bound


@pytest.mark.asyncio
async def test_forecast_based_on_commutes(db_session, thirty_day_trend):
    forecast = await TimeSeriesAnalyticsService.forecast_next_commute(db_session, "Monday")
    assert forecast.based_on_n_commutes > 0


@pytest.mark.asyncio
async def test_forecast_empty_db_returns_default(db_session):
    forecast = await TimeSeriesAnalyticsService.forecast_next_commute(db_session, "Monday")
    # Should return a sensible default without raising
    assert forecast.expected_minutes > 0
    assert forecast.confidence == "low"
    assert forecast.based_on_n_commutes == 0
