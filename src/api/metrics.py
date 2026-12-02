"""API endpoints for metrics and monitoring."""

import logging

from fastapi import APIRouter, Query

from src.services.route_metrics import route_metrics_collector

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/metrics", tags=["metrics"])


@router.get("/summary")
async def get_metrics_summary(
    last_n: int = Query(100, description="Number of recent requests to analyze", ge=1, le=1000),
):
    """Get summary statistics for recent route requests.

    Returns metrics including:
    - Total requests and health rate
    - Average response time
    - Average routes returned
    - API call statistics
    - Top validation errors

    Args:
        last_n: Number of recent requests to analyze (default: 100)

    Returns:
        Summary statistics dictionary
    """
    summary = route_metrics_collector.get_summary(last_n=last_n)
    return summary


@router.get("/failing")
async def get_failing_requests(
    threshold: float = Query(70.0, description="Quality score threshold", ge=0.0, le=100.0),
    limit: int = Query(20, description="Maximum number of results", ge=1, le=100),
):
    """Get requests with quality scores below threshold.

    Useful for debugging and identifying problematic routes.

    Args:
        threshold: Quality score threshold (0-100, default: 70)
        limit: Maximum number of results to return

    Returns:
        List of failing requests with details
    """
    failing = route_metrics_collector.get_failing_requests(threshold=threshold)

    # Convert to dicts and limit results
    results = [m.to_dict() for m in failing[:limit]]

    return {
        "threshold": threshold,
        "total_failing": len(failing),
        "showing": len(results),
        "requests": results,
    }


@router.get("/health")
async def get_system_health():
    """Get overall system health status.

    Returns:
        Health status with metrics
    """
    summary = route_metrics_collector.get_summary(last_n=100)

    # Determine health status
    health_rate = summary.get("health_rate_pct", 0)
    avg_quality = summary.get("avg_quality_score", 0)
    avg_response_time = summary.get("avg_response_time_ms", 0)

    is_healthy = health_rate >= 90 and avg_quality >= 70 and avg_response_time < 5000

    status = "healthy" if is_healthy else "degraded"

    return {
        "status": status,
        "health_rate_pct": health_rate,
        "avg_quality_score": avg_quality,
        "avg_response_time_ms": avg_response_time,
        "checks": {
            "health_rate": "pass" if health_rate >= 90 else "fail",
            "quality_score": "pass" if avg_quality >= 70 else "fail",
            "response_time": "pass" if avg_response_time < 5000 else "fail",
        },
    }


@router.post("/export")
async def export_metrics(filepath: str | None = "metrics.json"):
    """Export metrics to JSON file.

    Args:
        filepath: Path to export file (default: metrics.json)

    Returns:
        Export confirmation
    """
    try:
        route_metrics_collector.export_metrics(filepath)
        return {
            "success": True,
            "filepath": filepath,
            "total_metrics": len(route_metrics_collector.metrics),
        }
    except Exception as e:
        logger.error(f"Failed to export metrics: {e}")
        return {
            "success": False,
            "error": str(e),
        }
