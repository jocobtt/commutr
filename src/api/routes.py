"""API routes for route calculation and management."""

import json
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
from fastapi import APIRouter, HTTPException, Request, status

from src.api.schemas import (
    ActualChoice,
    DecisionSummary,
    Disruption,
    DisruptionsResponse,
    RankedOption,
    Route,
    RouteRequest,
    RouteSegment,
    RoutesResponse,
    SystemStatus,
    UserPreferences,
)
from src.config import settings
from src.middleware.rate_limiter import limiter

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/routes", response_model=RoutesResponse)
@limiter.limit("10/minute")
async def calculate_routes(request: Request, body: RouteRequest) -> RoutesResponse:
    """
    Calculate optimal routes from origin to destination using LLM-powered optimization.

    Takes into account:
    - Multiple transportation modes (metro, bus, bike, walk, drive)
    - Real-time transit data and delays
    - Current weather conditions
    - User preferences
    - Hybrid route options (bike + metro, etc.)
    - LLM reasoning for intelligent route selection

    Returns ranked list of route options with detailed segments.
    """
    logger.info(f"Calculating routes from {body.origin} to {body.destination}")

    # Use current time if no departure time specified
    departure = body.departure_time or datetime.now(tz=ZoneInfo("America/New_York"))

    # Get LLM-powered route optimization
    from src.routing.optimizer import UnknownPlaceError, route_optimizer

    try:
        result = await route_optimizer.get_optimal_route(
            origin=body.origin,
            destination=body.destination,
            departure_time=departure,
            preferences=body.preferences.model_dump() if body.preferences else None,
        )

        # Convert recommended route to API response format
        recommended_route = result["recommended_route"]

        # Build route segments
        segments = []
        for seg in recommended_route.get("segments", []):
            segments.append(
                RouteSegment(
                    mode=seg.get("mode", "unknown"),
                    duration_minutes=seg.get("duration_minutes", 0),
                    distance_miles=seg.get("distance_miles"),
                    instructions=seg.get("description", ""),
                    line=seg.get("line"),
                    from_station=seg.get("from_station"),
                    to_station=seg.get("to_station"),
                    next_train_minutes=seg.get("next_departure_minutes"),
                )
            )

        # Reasoning: the scored engine's explanation, else the LLM's
        decision = result.get("decision")
        llm_analysis = result.get("llm_analysis", {})
        weather_impact = result.get("reasoning") or llm_analysis.get("reasoning", "")

        route = Route(
            id=recommended_route.get("id", "route-001"),
            duration_minutes=recommended_route.get("duration_minutes", 0),
            segments=segments,
            weather_impact=weather_impact[:200] if weather_impact else None,
            score=(
                round(decision["confidence"] * 100)
                if decision
                else (llm_analysis.get("confidence", "medium") == "high" and 95) or 75
            ),
            arrival_time=departure,
            distance_miles=sum(s.distance_miles for s in segments if s.distance_miles),
        )

        summary = None
        if decision:
            summary = DecisionSummary(
                decision_id=result.get("decision_id"),
                chosen=decision["chosen"],
                confidence=decision["confidence"],
                explanation=decision["explanation"],
                ranked=[
                    RankedOption(
                        mode=o["mode"],
                        minutes=o["minutes"],
                        cost_usd=o["cost_usd"],
                        probability=o["probability"],
                        feasible=o["feasible"],
                        reason=o["reason"],
                    )
                    for o in decision["ranked"]
                ],
            )

        return RoutesResponse(
            routes=[route],
            origin=body.origin,
            destination=body.destination,
            method=result.get("method"),
            decision=summary,
        )

    except UnknownPlaceError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        # The details go to the log only: exception text can carry URLs with API keys.
        logger.error(f"Error calculating routes: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to calculate routes",
        ) from e


@router.post("/decisions/{decision_id}/actual", status_code=status.HTTP_204_NO_CONTENT)
async def record_actual_choice(decision_id: str, body: ActualChoice) -> None:
    """Record which mode you actually used for a recommendation (feeds weight fitting)."""
    from src.routing.choice_model import record_actual

    if not record_actual(decision_id, body.mode, settings.choice_log_path):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown decision id")


@router.get("/routes/{route_id}", response_model=Route)
async def get_route(route_id: str) -> Route:
    """
    Get details for a specific route by ID.

    Useful for retrieving previously calculated routes.
    """
    logger.info(f"Fetching route details for {route_id}")

    from src.services.cache import cache_service
    from src.services.database import get_route_recommendation

    # Check cache first
    cached = await cache_service.get(f"route:{route_id}")
    if cached:
        data = json.loads(cached)
        segments = [
            RouteSegment(
                mode=s.get("mode", "unknown"),
                duration_minutes=s.get("duration_minutes", 0),
                distance_miles=s.get("distance_miles"),
                instructions=s.get("description", ""),
                line=s.get("line"),
                from_station=s.get("from_station"),
                to_station=s.get("to_station"),
                next_train_minutes=s.get("next_departure_minutes"),
            )
            for s in data.get("segments", [])
        ]
        return Route(
            id=route_id,
            duration_minutes=data.get("duration_minutes", 0),
            segments=segments,
            score=data.get("score", 75),
            arrival_time=datetime.now(tz=ZoneInfo("America/New_York")),
            distance_miles=sum(s.distance_miles for s in segments if s.distance_miles),
        )

    # Fall back to DB
    rec = await get_route_recommendation(route_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Route {route_id} not found")

    route_data = json.loads(rec.route_details_json) if rec.route_details_json else {}
    segments = [
        RouteSegment(
            mode=s.get("mode", "unknown"),
            duration_minutes=s.get("duration_minutes", 0),
            distance_miles=s.get("distance_miles"),
            instructions=s.get("description", ""),
            line=s.get("line"),
            from_station=s.get("from_station"),
            to_station=s.get("to_station"),
            next_train_minutes=s.get("next_departure_minutes"),
        )
        for s in route_data.get("segments", [])
    ]
    return Route(
        id=route_id,
        duration_minutes=route_data.get("duration_minutes", rec.predicted_duration_minutes),
        segments=segments,
        score=route_data.get("score", 75),
        arrival_time=datetime.now(tz=ZoneInfo("America/New_York")),
        distance_miles=sum(s.distance_miles for s in segments if s.distance_miles),
    )


@router.get("/status", response_model=SystemStatus)
async def get_system_status() -> SystemStatus:
    """
    Get system health and API connectivity status.

    Returns the operational status of all external services:
    - WMATA API
    - Weather API
    - Maps API

    Also includes data freshness information.
    """
    logger.info("Checking system status")

    if settings.demo_mode:
        return SystemStatus(
            status="demo",
            wmata_status="simulated",
            weather_status="simulated",
            maps_status="simulated",
            last_data_update=datetime.now(tz=ZoneInfo("America/New_York")),
            version="0.1.0",
        )

    from src.services.cache import cache_service
    from src.services.weather import weather_client
    from src.services.wmata import wmata_client

    wmata_ok = False
    weather_ok = False

    try:
        await wmata_client.get_rail_incidents()
        wmata_ok = True
    except (TimeoutError, httpx.HTTPError, OSError):
        pass

    try:
        weather_ok = await weather_client.health_check()
    except (TimeoutError, httpx.HTTPError, OSError):
        pass

    try:
        await cache_service.get("health_check")
    except (OSError, ConnectionError):
        pass

    return SystemStatus(
        status="operational" if wmata_ok else "degraded",
        wmata_status="connected"
        if wmata_ok
        else ("not_configured" if not settings.wmata_api_key else "error"),
        weather_status="connected"
        if weather_ok
        else ("not_configured" if not settings.weather_api_key else "error"),
        maps_status="connected" if settings.maps_api_key else "not_configured",
        last_data_update=datetime.now(tz=ZoneInfo("America/New_York")),
        version="0.1.0",
    )


@router.post("/preferences", response_model=UserPreferences)
async def update_preferences(preferences: UserPreferences) -> UserPreferences:
    """
    Update user routing preferences.

    Preferences include:
    - Avoid specific modes (buses, metro)
    - Prefer certain modes (bike)
    - Maximum walking/biking distances
    - Other routing constraints

    These preferences affect route calculation scoring.
    """
    logger.info(f"Updating user preferences: {preferences}")

    from src.services.cache import cache_service

    await cache_service.set(
        "preferences:default", json.dumps(preferences.model_dump()), ttl=86400 * 30
    )
    return preferences


@router.get("/disruptions", response_model=DisruptionsResponse)
async def get_disruptions() -> DisruptionsResponse:
    """
    Get current transit service disruptions and alerts.

    Returns real-time information about:
    - Metro delays and incidents
    - Bus detours
    - Station closures
    - Planned maintenance

    Data sourced from WMATA real-time feeds.
    """
    logger.info("Fetching current service disruptions")

    from src.services.wmata import wmata_client

    try:
        incidents_data = await wmata_client.get_rail_incidents()
        incidents = incidents_data.get("Incidents", [])
        disruptions = [
            Disruption(
                id=inc.get("IncidentID", f"inc-{i}"),
                type=inc.get("IncidentType", "Alert"),
                title=inc.get("Description", "")[:100],
                description=inc.get("Description", ""),
                affected_lines=[
                    line
                    for line in (
                        token.strip()
                        for token in inc.get("LinesAffected", "").replace(";", ",").split(",")
                    )
                    if line
                ],
                severity="high" if "delay" in inc.get("Description", "").lower() else "medium",
            )
            for i, inc in enumerate(incidents)
        ]
    except Exception as e:
        logger.error(f"Error fetching disruptions: {e}")
        disruptions = []

    return DisruptionsResponse(disruptions=disruptions)


@router.get("/scheduler/status")
async def get_scheduler_status():
    """
    Get notification scheduler status and next run times.

    Shows when the next morning and evening notifications will be sent.
    """
    from src.services.scheduler import commute_scheduler

    next_runs = commute_scheduler.get_next_run_times()

    return {
        "is_running": commute_scheduler.is_running,
        "morning_notification_time": settings.morning_notification_time,
        "evening_notification_time": settings.evening_notification_time,
        "next_runs": next_runs,
        "sms_enabled": settings.enable_sms_notifications,
    }


@router.post("/scheduler/test/morning")
@limiter.limit("5/minute")
async def test_morning_notification(request: Request):
    """
    Trigger a test morning notification immediately.

    Useful for testing the notification format and delivery.
    """
    from src.services.scheduler import commute_scheduler

    logger.info("Triggering test morning notification")
    await commute_scheduler.send_morning_notification()

    return {"status": "sent", "type": "morning"}


@router.post("/scheduler/test/evening")
@limiter.limit("5/minute")
async def test_evening_notification(request: Request):
    """
    Trigger a test evening notification immediately.

    Useful for testing the notification format and delivery.
    """
    from src.services.scheduler import commute_scheduler

    logger.info("Triggering test evening notification")
    await commute_scheduler.send_evening_notification()

    return {"status": "sent", "type": "evening"}
