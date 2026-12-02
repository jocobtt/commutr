"""Commute pattern analysis service.

Aggregates historical route data to identify repeatable patterns
that the LLM can use when making new recommendations.
"""

import logging
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)

# Day index mapping: Python weekday() returns 0=Monday, 6=Sunday
_DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


@dataclass
class DayOfWeekPattern:
    """Pattern data for a specific day of the week."""

    day_name: str
    day_index: int  # 0=Monday, 6=Sunday
    count: int
    avg_actual_minutes: float
    avg_predicted_minutes: float
    avg_prediction_error_minutes: float  # positive = slower than predicted
    avg_user_rating: float | None


@dataclass
class WeatherImpactPattern:
    """Pattern data for a specific weather condition."""

    weather_condition: str
    count: int
    avg_actual_minutes: float
    delay_probability: float  # fraction of trips where actual > predicted + 5 min
    avg_prediction_error_minutes: float


@dataclass
class RouteTypeAccuracy:
    """Prediction accuracy statistics for a specific route type."""

    route_type: str
    count: int
    avg_prediction_error_minutes: float
    on_time_pct: float  # % where |error| <= 5 min
    avg_user_rating: float | None
    days_analyzed: int


@dataclass
class PredictionDrift:
    """Trend: are predictions getting better or worse over time?"""

    days_analyzed: int
    week_over_week_error_change: float  # positive = getting WORSE
    first_half_avg_error: float
    second_half_avg_error: float
    trend: str  # "improving", "degrading", "stable"
    data_points: int


class CommutePatternsService:
    """Service for querying and aggregating historical commute patterns.

    All methods are read-only and accept an AsyncSession parameter,
    following the same pattern as RouteHistoryRepository.
    """

    @staticmethod
    async def get_day_of_week_patterns(
        session: AsyncSession,
        days: int = 90,
    ) -> list[DayOfWeekPattern]:
        """Get average commute performance grouped by day of week.

        Args:
            session: Database session
            days: Number of days of history to analyze

        Returns:
            List of DayOfWeekPattern ordered Monday through Sunday
        """
        cutoff = datetime.utcnow() - timedelta(days=days)

        # Fetch raw rows and group in Python to avoid SQLite day-of-week
        # numbering inconsistencies (strftime %w returns 0=Sunday)
        query = text("""
            SELECT date, duration_actual, duration_predicted, user_rating
            FROM route_history
            WHERE date >= :cutoff
              AND duration_actual IS NOT NULL
            ORDER BY date ASC
        """)
        result = await session.execute(query, {"cutoff": cutoff})
        rows = result.fetchall()

        if not rows:
            return []

        # Group by day of week
        day_groups: dict[int, list[dict]] = defaultdict(list)
        for row in rows:
            try:
                if isinstance(row.date, str):
                    dt = datetime.fromisoformat(row.date)
                else:
                    dt = row.date
                dow = dt.weekday()  # 0=Monday, 6=Sunday
                day_groups[dow].append(
                    {
                        "actual": row.duration_actual,
                        "predicted": row.duration_predicted,
                        "rating": row.user_rating,
                    }
                )
            except (ValueError, AttributeError):
                continue

        patterns = []
        for dow in sorted(day_groups.keys()):
            group = day_groups[dow]
            actuals = [r["actual"] for r in group]
            predicteds = [r["predicted"] for r in group]
            errors = [a - p for a, p in zip(actuals, predicteds, strict=False)]
            ratings = [r["rating"] for r in group if r["rating"] is not None]

            patterns.append(
                DayOfWeekPattern(
                    day_name=_DAY_NAMES[dow],
                    day_index=dow,
                    count=len(group),
                    avg_actual_minutes=sum(actuals) / len(actuals),
                    avg_predicted_minutes=sum(predicteds) / len(predicteds),
                    avg_prediction_error_minutes=sum(errors) / len(errors),
                    avg_user_rating=sum(ratings) / len(ratings) if ratings else None,
                )
            )

        return patterns

    @staticmethod
    async def get_weather_impact_patterns(
        session: AsyncSession,
        days: int = 90,
    ) -> list[WeatherImpactPattern]:
        """Get commute performance grouped by weather condition.

        Args:
            session: Database session
            days: Number of days of history to analyze

        Returns:
            List of WeatherImpactPattern, ordered by count descending
        """
        cutoff = datetime.utcnow() - timedelta(days=days)

        query = text("""
            SELECT weather_condition, duration_actual, duration_predicted
            FROM route_history
            WHERE date >= :cutoff
              AND duration_actual IS NOT NULL
              AND weather_condition IS NOT NULL
              AND weather_condition != ''
            ORDER BY date ASC
        """)
        result = await session.execute(query, {"cutoff": cutoff})
        rows = result.fetchall()

        if not rows:
            return []

        # Group by weather condition
        weather_groups: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            weather_groups[row.weather_condition].append(
                {
                    "actual": row.duration_actual,
                    "predicted": row.duration_predicted,
                }
            )

        patterns = []
        for condition, group in weather_groups.items():
            actuals = [r["actual"] for r in group]
            predicteds = [r["predicted"] for r in group]
            errors = [a - p for a, p in zip(actuals, predicteds, strict=False)]
            # Delay = actual exceeded predicted by > 5 min
            delays = sum(1 for e in errors if e > 5)

            patterns.append(
                WeatherImpactPattern(
                    weather_condition=condition,
                    count=len(group),
                    avg_actual_minutes=sum(actuals) / len(actuals),
                    delay_probability=delays / len(group),
                    avg_prediction_error_minutes=sum(errors) / len(errors),
                )
            )

        # Sort by count descending (most common first)
        patterns.sort(key=lambda p: p.count, reverse=True)
        return patterns

    @staticmethod
    async def get_route_type_accuracy(
        session: AsyncSession,
        route_type: str,
        days: int = 30,
    ) -> RouteTypeAccuracy | None:
        """Get prediction accuracy for a specific route type.

        Args:
            session: Database session
            route_type: Route type string (e.g., "metro", "bike+metro", "drive")
            days: Number of days of history to analyze

        Returns:
            RouteTypeAccuracy or None if no data
        """
        cutoff = datetime.utcnow() - timedelta(days=days)

        query = text("""
            SELECT duration_actual, duration_predicted, user_rating
            FROM route_history
            WHERE date >= :cutoff
              AND route_type = :route_type
              AND duration_actual IS NOT NULL
            ORDER BY date ASC
        """)
        result = await session.execute(query, {"cutoff": cutoff, "route_type": route_type})
        rows = result.fetchall()

        if not rows:
            return None

        actuals = [r.duration_actual for r in rows]
        predicteds = [r.duration_predicted for r in rows]
        errors = [a - p for a, p in zip(actuals, predicteds, strict=False)]
        on_time = sum(1 for e in errors if abs(e) <= 5)
        ratings = [r.user_rating for r in rows if r.user_rating is not None]

        return RouteTypeAccuracy(
            route_type=route_type,
            count=len(rows),
            avg_prediction_error_minutes=sum(errors) / len(errors),
            on_time_pct=on_time / len(errors) * 100,
            avg_user_rating=sum(ratings) / len(ratings) if ratings else None,
            days_analyzed=days,
        )

    @staticmethod
    async def get_prediction_drift(
        session: AsyncSession,
        days: int = 14,
    ) -> PredictionDrift:
        """Check if prediction accuracy is improving or degrading over time.

        Splits the window into two halves and compares average prediction error.

        Args:
            session: Database session
            days: Number of days to analyze (split into two halves)

        Returns:
            PredictionDrift with trend direction
        """
        cutoff = datetime.utcnow() - timedelta(days=days)

        query = text("""
            SELECT date, duration_actual - duration_predicted AS error
            FROM route_history
            WHERE date >= :cutoff
              AND duration_actual IS NOT NULL
            ORDER BY date ASC
        """)
        result = await session.execute(query, {"cutoff": cutoff})
        rows = result.fetchall()

        if len(rows) < 4:
            return PredictionDrift(
                days_analyzed=days,
                week_over_week_error_change=0.0,
                first_half_avg_error=0.0,
                second_half_avg_error=0.0,
                trend="stable",
                data_points=len(rows),
            )

        errors = [r.error for r in rows]
        mid = len(errors) // 2
        first_half = errors[:mid]
        second_half = errors[mid:]

        first_avg = sum(first_half) / len(first_half)
        second_avg = sum(second_half) / len(second_half)
        change = second_avg - first_avg  # positive = degrading

        if change < -1.0:
            trend = "improving"
        elif change > 1.0:
            trend = "degrading"
        else:
            trend = "stable"

        return PredictionDrift(
            days_analyzed=days,
            week_over_week_error_change=round(change, 2),
            first_half_avg_error=round(first_avg, 2),
            second_half_avg_error=round(second_avg, 2),
            trend=trend,
            data_points=len(errors),
        )

    @staticmethod
    async def get_relevant_context(
        session: AsyncSession,
        day_of_week: str,
        weather: str | None,
        time_of_day: str,
    ) -> str:
        """Build a compact historical context string for LLM system prompt injection.

        Returns empty string when there is insufficient data — never raises.

        Args:
            session: Database session
            day_of_week: Day name (e.g., "Monday")
            weather: Current weather condition (e.g., "rain", "clear") or None
            time_of_day: One of "morning_rush", "evening_rush", "off_peak"

        Returns:
            Formatted context string or "" if no data available
        """
        try:
            svc = CommutePatternsService

            dow_patterns = await svc.get_day_of_week_patterns(session, days=90)
            weather_patterns = (
                await svc.get_weather_impact_patterns(session, days=90) if weather else []
            )
            drift = await svc.get_prediction_drift(session, days=14)

            # Need meaningful data to inject context
            if not dow_patterns:
                return ""

            lines = ["HISTORICAL CONTEXT (last 90 days):"]

            # Day of week insight
            day_pattern = next(
                (p for p in dow_patterns if p.day_name.lower() == day_of_week.lower()),
                None,
            )
            if day_pattern and day_pattern.count >= 3:
                err = day_pattern.avg_prediction_error_minutes
                sign = "+" if err >= 0 else ""
                lines.append(
                    f"- {day_of_week}s: avg {day_pattern.avg_actual_minutes:.0f} min actual "
                    f"(predicted {day_pattern.avg_predicted_minutes:.0f}), "
                    f"{sign}{err:.1f} min vs prediction typical"
                )

            # Weather impact insight
            if weather:
                weather_pattern = next(
                    (p for p in weather_patterns if p.weather_condition.lower() == weather.lower()),
                    None,
                )
                if weather_pattern and weather_pattern.count >= 2:
                    lines.append(
                        f"- {weather.title()} conditions: "
                        f"{weather_pattern.delay_probability * 100:.0f}% delay probability, "
                        f"avg {weather_pattern.avg_prediction_error_minutes:+.1f} min vs predictions"
                    )

            # Prediction drift insight
            if drift.data_points >= 5 and drift.trend != "stable":
                direction = "↑ improving" if drift.trend == "improving" else "↓ degrading"
                lines.append(
                    f"- Prediction trend (14d): {direction} "
                    f"(error {drift.first_half_avg_error:+.1f} → {drift.second_half_avg_error:+.1f} min)"
                )

            # Only return context if we have meaningful lines beyond the header
            if len(lines) <= 1:
                return ""

            return "\n".join(lines)

        except Exception as e:
            logger.warning(f"Could not load historical commute context: {e}")
            return ""
