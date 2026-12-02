"""Time series analytics for commute history.

Implements rolling window analysis, anomaly detection (Z-score),
trend detection, and simple duration forecasting.
All calculations use Python stdlib only — no scikit-learn or scipy.
"""

import logging
import statistics
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)

_MIN_DATA_POINTS = 5  # Minimum samples before producing meaningful statistics


@dataclass
class RollingWindowStats:
    """Descriptive statistics over a rolling time window."""

    window_days: int
    count: int
    mean_minutes: float
    std_dev_minutes: float
    min_minutes: float
    max_minutes: float
    median_minutes: float
    p75_minutes: float
    p95_minutes: float


@dataclass
class AnomalyResult:
    """Result of anomaly detection for a single commute duration."""

    is_anomaly: bool
    z_score: float
    duration_minutes: float
    baseline_mean: float
    baseline_std: float
    severity: str  # "normal" | "mild" | "significant"
    explanation: str


@dataclass
class TrendResult:
    """Linear trend in commute duration over a time window."""

    direction: str  # "increasing" | "decreasing" | "stable"
    slope_min_per_day: float  # positive = getting longer each day
    confidence: str  # "high" (>10 pts) | "medium" (5-10) | "low" (<5)
    window_days: int
    data_points: int


@dataclass
class ForecastResult:
    """Forecasted duration for an upcoming commute."""

    expected_minutes: float
    lower_bound: float  # mean - 1 std_dev
    upper_bound: float  # mean + 1 std_dev
    confidence: str  # "high" | "medium" | "low"
    based_on_n_commutes: int
    day_of_week_adjustment: float  # delta applied from day-of-week pattern
    weather_adjustment: float  # delta applied from weather pattern


def _percentile(data: list[float], pct: float) -> float:
    """Compute percentile without scipy.

    Args:
        data: List of numeric values (need not be sorted)
        pct: Percentile to compute (0-100)

    Returns:
        Interpolated percentile value
    """
    if not data:
        return 0.0
    s = sorted(data)
    k = (len(s) - 1) * pct / 100
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _ols(x: list[float], y: list[float]) -> tuple[float, float]:
    """Ordinary least squares linear regression.

    Args:
        x: Independent variable values
        y: Dependent variable values

    Returns:
        (slope, intercept) tuple
    """
    n = len(x)
    if n < 2:
        return 0.0, (sum(y) / n if n > 0 else 0.0)
    sx = sum(x)
    sy = sum(y)
    sxy = sum(xi * yi for xi, yi in zip(x, y, strict=False))
    sxx = sum(xi**2 for xi in x)
    denom = n * sxx - sx**2
    if denom == 0:
        return 0.0, sy / n
    slope = (n * sxy - sx * sy) / denom
    intercept = (sy - slope * sx) / n
    return slope, intercept


class TimeSeriesAnalyticsService:
    """Rolling window and trend analysis for commute time series.

    All methods accept an AsyncSession parameter and are read-only,
    following the same pattern as CommutePatternsService.
    """

    @staticmethod
    async def get_rolling_stats(
        session: AsyncSession,
        window_days: int = 30,
    ) -> RollingWindowStats:
        """Compute descriptive statistics over a rolling time window.

        Args:
            session: Database session
            window_days: Number of days to include

        Returns:
            RollingWindowStats with count, mean, std, percentiles
        """
        cutoff = datetime.utcnow() - timedelta(days=window_days)

        query = text("""
            SELECT duration_actual
            FROM route_history
            WHERE date >= :cutoff
              AND duration_actual IS NOT NULL
            ORDER BY date ASC
        """)
        result = await session.execute(query, {"cutoff": cutoff})
        rows = result.fetchall()

        if not rows:
            return RollingWindowStats(
                window_days=window_days,
                count=0,
                mean_minutes=0.0,
                std_dev_minutes=0.0,
                min_minutes=0.0,
                max_minutes=0.0,
                median_minutes=0.0,
                p75_minutes=0.0,
                p95_minutes=0.0,
            )

        values = [float(r.duration_actual) for r in rows]
        return RollingWindowStats(
            window_days=window_days,
            count=len(values),
            mean_minutes=round(statistics.mean(values), 2),
            std_dev_minutes=round(statistics.stdev(values) if len(values) > 1 else 0.0, 2),
            min_minutes=min(values),
            max_minutes=max(values),
            median_minutes=round(statistics.median(values), 2),
            p75_minutes=round(_percentile(values, 75), 2),
            p95_minutes=round(_percentile(values, 95), 2),
        )

    @staticmethod
    async def detect_anomaly(
        session: AsyncSession,
        duration_minutes: float,
        window_days: int = 30,
    ) -> AnomalyResult:
        """Detect whether a commute duration is anomalously long or short.

        Uses Z-score against the rolling baseline. Returns is_anomaly=False
        when there is insufficient data (< 5 commutes).

        Args:
            session: Database session
            duration_minutes: The commute duration to evaluate
            window_days: Baseline window size in days

        Returns:
            AnomalyResult with z_score and severity
        """
        stats = await TimeSeriesAnalyticsService.get_rolling_stats(session, window_days)

        if stats.count < _MIN_DATA_POINTS or stats.std_dev_minutes == 0:
            return AnomalyResult(
                is_anomaly=False,
                z_score=0.0,
                duration_minutes=duration_minutes,
                baseline_mean=stats.mean_minutes,
                baseline_std=stats.std_dev_minutes,
                severity="normal",
                explanation="Insufficient data for anomaly detection",
            )

        z = (duration_minutes - stats.mean_minutes) / stats.std_dev_minutes

        if abs(z) > 2.5:
            severity = "significant"
            is_anomaly = True
            direction = "longer" if z > 0 else "shorter"
            explanation = (
                f"Commute was {abs(duration_minutes - stats.mean_minutes):.0f} min "
                f"{direction} than the {window_days}-day average "
                f"({stats.mean_minutes:.0f} min)"
            )
        elif abs(z) > 1.5:
            severity = "mild"
            is_anomaly = True
            direction = "longer" if z > 0 else "shorter"
            explanation = (
                f"Commute was slightly {direction} than usual "
                f"(z={z:.1f}, baseline {stats.mean_minutes:.0f} min)"
            )
        else:
            severity = "normal"
            is_anomaly = False
            explanation = f"Normal commute duration (z={z:.1f})"

        return AnomalyResult(
            is_anomaly=is_anomaly,
            z_score=round(z, 2),
            duration_minutes=duration_minutes,
            baseline_mean=stats.mean_minutes,
            baseline_std=stats.std_dev_minutes,
            severity=severity,
            explanation=explanation,
        )

    @staticmethod
    async def detect_trend(
        session: AsyncSession,
        window_days: int = 14,
    ) -> TrendResult:
        """Detect whether commute duration is trending up or down.

        Uses ordinary least squares on ordinal day numbers.

        Args:
            session: Database session
            window_days: Number of days to analyze

        Returns:
            TrendResult with direction and slope
        """
        cutoff = datetime.utcnow() - timedelta(days=window_days)

        query = text("""
            SELECT date, duration_actual
            FROM route_history
            WHERE date >= :cutoff
              AND duration_actual IS NOT NULL
            ORDER BY date ASC
        """)
        result = await session.execute(query, {"cutoff": cutoff})
        rows = result.fetchall()

        n = len(rows)

        if n < 3:
            return TrendResult(
                direction="stable",
                slope_min_per_day=0.0,
                confidence="low",
                window_days=window_days,
                data_points=n,
            )

        # Use ordinal day numbers as x (0, 1, 2, ...)
        x = list(range(n))
        y = [float(r.duration_actual) for r in rows]

        slope, _ = _ols(x, y)

        # Interpret slope: > 0.5 min/day = increasing, < -0.5 = decreasing
        if slope > 0.5:
            direction = "increasing"
        elif slope < -0.5:
            direction = "decreasing"
        else:
            direction = "stable"

        confidence = "high" if n > 10 else "medium" if n >= 5 else "low"

        return TrendResult(
            direction=direction,
            slope_min_per_day=round(slope, 3),
            confidence=confidence,
            window_days=window_days,
            data_points=n,
        )

    @staticmethod
    async def forecast_next_commute(
        session: AsyncSession,
        day_of_week: str,
        weather_condition: str | None = None,
    ) -> ForecastResult:
        """Forecast expected duration for the next commute.

        Uses 30-day rolling mean as the baseline, then applies
        day-of-week and weather adjustments from CommutePatternsService.

        Args:
            session: Database session
            day_of_week: Day name (e.g., "Monday")
            weather_condition: Expected weather or None

        Returns:
            ForecastResult with expected duration and confidence bounds
        """
        # Lazy import to avoid circular imports
        from src.services.commute_patterns import CommutePatternsService

        stats = await TimeSeriesAnalyticsService.get_rolling_stats(session, window_days=30)

        if stats.count == 0:
            return ForecastResult(
                expected_minutes=45.0,  # sensible DC commute default
                lower_bound=35.0,
                upper_bound=55.0,
                confidence="low",
                based_on_n_commutes=0,
                day_of_week_adjustment=0.0,
                weather_adjustment=0.0,
            )

        baseline = stats.mean_minutes
        std = stats.std_dev_minutes

        # Day-of-week adjustment
        dow_adj = 0.0
        try:
            dow_patterns = await CommutePatternsService.get_day_of_week_patterns(session, days=90)
            day_pattern = next(
                (p for p in dow_patterns if p.day_name.lower() == day_of_week.lower()),
                None,
            )
            if day_pattern and day_pattern.count >= 3:
                # Adjustment = how much this day deviates from the overall mean
                dow_adj = day_pattern.avg_actual_minutes - baseline
        except Exception as e:
            logger.debug(f"Could not compute dow adjustment: {e}")

        # Weather adjustment
        weather_adj = 0.0
        if weather_condition:
            try:
                weather_patterns = await CommutePatternsService.get_weather_impact_patterns(
                    session, days=90
                )
                weather_pattern = next(
                    (
                        p
                        for p in weather_patterns
                        if p.weather_condition.lower() == weather_condition.lower()
                    ),
                    None,
                )
                if weather_pattern and weather_pattern.count >= 2:
                    # Adjustment = how much this weather condition deviates from the overall mean
                    weather_adj = weather_pattern.avg_actual_minutes - baseline
            except Exception as e:
                logger.debug(f"Could not compute weather adjustment: {e}")

        expected = baseline + dow_adj + weather_adj
        confidence = (
            "high" if stats.count > 20 else "medium" if stats.count >= _MIN_DATA_POINTS else "low"
        )

        return ForecastResult(
            expected_minutes=round(expected, 1),
            lower_bound=round(max(0.0, expected - std), 1),
            upper_bound=round(expected + std, 1),
            confidence=confidence,
            based_on_n_commutes=stats.count,
            day_of_week_adjustment=round(dow_adj, 1),
            weather_adjustment=round(weather_adj, 1),
        )
