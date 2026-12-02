"""Analytics API endpoints for commute pattern and time series analysis."""

import logging

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from src.services.commute_patterns import CommutePatternsService
from src.services.database import get_db
from src.services.time_series import TimeSeriesAnalyticsService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/analytics", tags=["analytics"])


# =============================================================================
# Response Models
# =============================================================================


class DayPatternResponse(BaseModel):
    """Historical pattern for one day of the week."""

    day_name: str
    day_index: int
    count: int
    avg_actual_minutes: float
    avg_predicted_minutes: float
    avg_prediction_error_minutes: float
    avg_user_rating: float | None


class WeatherPatternResponse(BaseModel):
    """Historical impact of a specific weather condition."""

    weather_condition: str
    count: int
    avg_actual_minutes: float
    delay_probability: float
    avg_prediction_error_minutes: float


class PatternsResponse(BaseModel):
    """Aggregated commute patterns over a time window."""

    days_analyzed: int
    day_of_week_patterns: list[DayPatternResponse]
    weather_patterns: list[WeatherPatternResponse]


class RouteTypeAccuracyResponse(BaseModel):
    """Prediction accuracy statistics for a single route type."""

    route_type: str
    count: int
    avg_prediction_error_minutes: float
    on_time_pct: float
    avg_user_rating: float | None
    days_analyzed: int


class AccuracyTrendResponse(BaseModel):
    """Prediction accuracy trend over a time window."""

    window_days: int
    trend: str
    first_half_avg_error: float
    second_half_avg_error: float
    week_over_week_error_change: float
    data_points: int
    route_type_breakdown: list[RouteTypeAccuracyResponse]


class ForecastResponse(BaseModel):
    """Forecasted commute duration for given conditions."""

    day_of_week: str
    weather_condition: str | None
    expected_minutes: float
    lower_bound: float
    upper_bound: float
    confidence: str
    based_on_n_commutes: int
    day_of_week_adjustment: float
    weather_adjustment: float


# =============================================================================
# Endpoints
# =============================================================================


@router.get("/patterns", response_model=PatternsResponse)
async def get_patterns(
    days: int = Query(90, ge=7, le=365, description="Number of days to analyze"),
    db: AsyncSession = Depends(get_db),
) -> PatternsResponse:
    """Get historical commute patterns grouped by day of week and weather.

    Returns aggregated patterns showing:
    - How commute duration varies by day of week
    - How weather conditions affect delay probability
    - Average prediction error per condition

    Useful for understanding your personal commute trends.
    """
    svc = CommutePatternsService

    dow_patterns = await svc.get_day_of_week_patterns(db, days=days)
    weather_patterns = await svc.get_weather_impact_patterns(db, days=days)

    return PatternsResponse(
        days_analyzed=days,
        day_of_week_patterns=[
            DayPatternResponse(
                day_name=p.day_name,
                day_index=p.day_index,
                count=p.count,
                avg_actual_minutes=round(p.avg_actual_minutes, 1),
                avg_predicted_minutes=round(p.avg_predicted_minutes, 1),
                avg_prediction_error_minutes=round(p.avg_prediction_error_minutes, 1),
                avg_user_rating=round(p.avg_user_rating, 1) if p.avg_user_rating else None,
            )
            for p in dow_patterns
        ],
        weather_patterns=[
            WeatherPatternResponse(
                weather_condition=p.weather_condition,
                count=p.count,
                avg_actual_minutes=round(p.avg_actual_minutes, 1),
                delay_probability=round(p.delay_probability, 3),
                avg_prediction_error_minutes=round(p.avg_prediction_error_minutes, 1),
            )
            for p in weather_patterns
        ],
    )


@router.get("/accuracy", response_model=AccuracyTrendResponse)
async def get_accuracy_trend(
    days: int = Query(14, ge=7, le=90, description="Number of days to analyze"),
    db: AsyncSession = Depends(get_db),
) -> AccuracyTrendResponse:
    """Get prediction accuracy trend over time.

    Shows whether the system's predictions are improving or degrading,
    along with per-route-type accuracy breakdowns.

    Useful for evaluating the quality of route time estimates.
    """
    svc = CommutePatternsService

    drift = await svc.get_prediction_drift(db, days=days)

    # Get accuracy for the three main route types
    route_types = ["metro", "bike+metro", "drive"]
    accuracy_breakdown = []
    for rt in route_types:
        accuracy = await svc.get_route_type_accuracy(db, route_type=rt, days=days)
        if accuracy:
            accuracy_breakdown.append(
                RouteTypeAccuracyResponse(
                    route_type=accuracy.route_type,
                    count=accuracy.count,
                    avg_prediction_error_minutes=round(accuracy.avg_prediction_error_minutes, 1),
                    on_time_pct=round(accuracy.on_time_pct, 1),
                    avg_user_rating=round(accuracy.avg_user_rating, 1)
                    if accuracy.avg_user_rating
                    else None,
                    days_analyzed=accuracy.days_analyzed,
                )
            )

    return AccuracyTrendResponse(
        window_days=drift.days_analyzed,
        trend=drift.trend,
        first_half_avg_error=drift.first_half_avg_error,
        second_half_avg_error=drift.second_half_avg_error,
        week_over_week_error_change=drift.week_over_week_error_change,
        data_points=drift.data_points,
        route_type_breakdown=accuracy_breakdown,
    )


@router.get("/forecast", response_model=ForecastResponse)
async def get_forecast(
    day_of_week: str = Query(..., description="Day name (e.g., Monday)"),
    weather_condition: str | None = Query(
        None, description="Expected weather (rain, clear, snow, etc.)"
    ),
    db: AsyncSession = Depends(get_db),
) -> ForecastResponse:
    """Forecast expected commute duration for given conditions.

    Combines rolling 30-day baseline with day-of-week and weather adjustments
    to predict how long your next commute will likely take.

    Returns expected duration with confidence bounds (mean ± 1 std dev).
    """
    svc = TimeSeriesAnalyticsService

    forecast = await svc.forecast_next_commute(
        db,
        day_of_week=day_of_week,
        weather_condition=weather_condition,
    )

    return ForecastResponse(
        day_of_week=day_of_week,
        weather_condition=weather_condition,
        expected_minutes=forecast.expected_minutes,
        lower_bound=forecast.lower_bound,
        upper_bound=forecast.upper_bound,
        confidence=forecast.confidence,
        based_on_n_commutes=forecast.based_on_n_commutes,
        day_of_week_adjustment=forecast.day_of_week_adjustment,
        weather_adjustment=forecast.weather_adjustment,
    )
