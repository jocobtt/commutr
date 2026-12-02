"""Lightweight route recommendation metrics tracking."""

import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class RouteRequestMetrics:
    """Metrics for a single route request."""

    # Request info
    request_id: str
    timestamp: datetime
    origin: str
    destination: str

    # Performance
    total_time_ms: int
    api_calls: dict[str, int]  # {wmata: 10, mapbox: 15, ...}

    # Results
    num_routes_returned: int
    best_route_time_min: int | None = None
    best_route_line: str | None = None
    requires_transfer: bool | None = None

    # Validation
    all_routes_valid: bool = True
    validation_errors: list[str] = None

    def __post_init__(self):
        if self.validation_errors is None:
            self.validation_errors = []

    def to_dict(self) -> dict:
        """Convert to dictionary for logging."""
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d

    def is_healthy(self) -> bool:
        """Check if this request meets quality standards."""
        return (
            self.total_time_ms < 5000  # Under 5 seconds
            and self.num_routes_returned > 0  # Returned results
            and self.all_routes_valid  # All valid
            and sum(self.api_calls.values()) < 20  # Not too many API calls
        )

    def quality_score(self) -> float:
        """Calculate overall quality score (0-100)."""
        score = 100.0

        # Penalize slow responses
        if self.total_time_ms > 5000:
            score -= 30
        elif self.total_time_ms > 3000:
            score -= 15

        # Penalize excessive API calls
        total_calls = sum(self.api_calls.values())
        if total_calls > 20:
            score -= 20
        elif total_calls > 15:
            score -= 10

        # Penalize no results
        if self.num_routes_returned == 0:
            score -= 50

        # Penalize validation errors
        score -= len(self.validation_errors) * 10

        return max(0.0, score)


class RouteMetricsCollector:
    """Collect and analyze route recommendation metrics."""

    def __init__(self):
        """Initialize metrics collector."""
        self.metrics: list[RouteRequestMetrics] = []
        self.max_stored = 1000  # Keep last 1000 requests

    def record_request(
        self,
        request_id: str,
        origin: str,
        destination: str,
        start_time: float,
        routes: list[dict[str, Any]],
        api_calls: dict[str, int],
    ) -> RouteRequestMetrics:
        """Record metrics for a route request.

        Args:
            request_id: Unique request ID
            origin: Origin address
            destination: Destination address
            start_time: Request start time (from time.time())
            routes: List of calculated routes
            api_calls: API call counts

        Returns:
            RouteRequestMetrics
        """
        # Calculate elapsed time
        elapsed_ms = int((time.time() - start_time) * 1000)

        # Extract best route info
        best_route_time = None
        best_route_line = None
        requires_transfer = None

        if routes:
            best = routes[0]
            route_info = best.get("route", {})
            best_route_time = route_info.get("metro_time")
            best_route_line = route_info.get("primary_line")
            requires_transfer = route_info.get("requires_transfer")

        # Validate routes
        all_valid, errors = self._validate_routes(routes)

        # Create metrics
        metrics = RouteRequestMetrics(
            request_id=request_id,
            timestamp=datetime.utcnow(),
            origin=origin,
            destination=destination,
            total_time_ms=elapsed_ms,
            api_calls=api_calls,
            num_routes_returned=len(routes),
            best_route_time_min=best_route_time,
            best_route_line=best_route_line,
            requires_transfer=requires_transfer,
            all_routes_valid=all_valid,
            validation_errors=errors,
        )

        # Store metrics
        self.metrics.append(metrics)

        # Trim if too many
        if len(self.metrics) > self.max_stored:
            self.metrics = self.metrics[-self.max_stored :]

        # Log quality score
        score = metrics.quality_score()
        if score < 70:
            logger.warning(f"Low quality route request: {request_id}, score={score:.1f}")
        else:
            logger.info(f"Route request: {request_id}, score={score:.1f}, time={elapsed_ms}ms")

        return metrics

    def _validate_routes(self, routes: list[dict[str, Any]]) -> tuple[bool, list[str]]:
        """Validate routes for common issues.

        Returns:
            Tuple of (all_valid, error_list)
        """
        errors = []

        for i, route in enumerate(routes):
            route_info = route.get("route", {})

            # Check for invalid line connections
            set(route.get("line_codes", []) or [])
            dest_station = route_info.get("dest_station", {})
            dest_lines = set(dest_station.get("line_codes", []) or [])
            primary_line = route_info.get("primary_line")

            # A direct ride only works if the line serves the destination. Yellow reaches a
            # Silver-only station via a transfer (L'Enfant Plaza), which is valid.
            if (
                primary_line in {"YL", "GR"}
                and dest_lines
                and primary_line not in dest_lines
                and not route_info.get("requires_transfer")
            ):
                errors.append(
                    f"Route {i}: {primary_line} does not serve the destination and no transfer is planned"
                )

            # Check for missing required fields
            required_fields = ["metro_time", "primary_line", "access_time", "egress_time"]
            for field in required_fields:
                if field not in route_info or route_info[field] is None:
                    errors.append(f"Route {i}: Missing {field}")

            # Check for unrealistic times
            metro_time = route_info.get("metro_time", 0)
            if metro_time < 10 or metro_time > 90:
                errors.append(f"Route {i}: Unrealistic metro time {metro_time} minutes")

        return len(errors) == 0, errors

    def get_summary(self, last_n: int = 100) -> dict[str, Any]:
        """Get summary statistics for recent requests.

        Args:
            last_n: Number of recent requests to analyze

        Returns:
            Summary statistics
        """
        recent = self.metrics[-last_n:]

        if not recent:
            return {"error": "No metrics collected"}

        total = len(recent)
        healthy = sum(1 for m in recent if m.is_healthy())
        avg_time = sum(m.total_time_ms for m in recent) / total
        avg_routes = sum(m.num_routes_returned for m in recent) / total
        avg_quality = sum(m.quality_score() for m in recent) / total

        # API call stats
        total_api_calls = {}
        for m in recent:
            for api, count in m.api_calls.items():
                total_api_calls[api] = total_api_calls.get(api, 0) + count

        avg_api_calls = {api: count / total for api, count in total_api_calls.items()}

        # Most common errors
        all_errors = []
        for m in recent:
            all_errors.extend(m.validation_errors)

        error_counts = {}
        for error in all_errors:
            error_counts[error] = error_counts.get(error, 0) + 1

        return {
            "total_requests": total,
            "healthy_requests": healthy,
            "health_rate_pct": round(healthy / total * 100, 2),
            "avg_response_time_ms": round(avg_time, 2),
            "avg_routes_returned": round(avg_routes, 2),
            "avg_quality_score": round(avg_quality, 2),
            "avg_api_calls": {k: round(v, 2) for k, v in avg_api_calls.items()},
            "top_errors": sorted(error_counts.items(), key=lambda x: x[1], reverse=True)[:5],
        }

    def get_failing_requests(self, threshold: float = 70.0) -> list[RouteRequestMetrics]:
        """Get requests with quality score below threshold.

        Args:
            threshold: Quality score threshold (0-100)

        Returns:
            List of failing requests
        """
        return [m for m in self.metrics if m.quality_score() < threshold]

    def export_metrics(self, filepath: str):
        """Export metrics to JSON file for analysis.

        Args:
            filepath: Path to export file
        """
        data = [m.to_dict() for m in self.metrics]

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

        logger.info(f"Exported {len(data)} metrics to {filepath}")


# Global instance
route_metrics_collector = RouteMetricsCollector()
