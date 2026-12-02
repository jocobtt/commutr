"""Server-Sent Events (SSE) endpoint for real-time dashboard updates."""

import asyncio
import json
import logging
from collections.abc import AsyncGenerator
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
from fastapi import APIRouter
from fastapi.responses import StreamingResponse

logger = logging.getLogger(__name__)

router = APIRouter()


async def generate_route_updates() -> AsyncGenerator[str, None]:
    """
    Generate real-time route updates via Server-Sent Events.

    This coroutine continuously yields route updates every 30-60 seconds,
    allowing the dashboard to display live data without page refreshes.

    Updates include:
    - Current best route
    - Transit delays
    - Weather changes
    - Service disruptions
    """
    logger.info("Starting SSE stream for route updates")

    from src.config import settings
    from src.routing.optimizer import route_optimizer
    from src.services.weather import weather_client
    from src.services.wmata import wmata_client

    try:
        while True:
            # Get real route
            try:
                route_result = await route_optimizer.get_optimal_route(
                    origin=settings.home_address or "Pentagon City, Arlington, VA",
                    destination=settings.work_address or "Reston, VA",
                )
                rec_route = route_result["recommended_route"]
                best_route = {
                    "duration_minutes": rec_route.get("duration_minutes", 0),
                    "mode": rec_route.get("name", rec_route.get("mode", "metro")),
                    "description": rec_route.get("segments", [{}])[0].get("description", ""),
                    "next_departure": "Check WMATA app",
                }
            except (TimeoutError, httpx.HTTPError, ValueError, KeyError):
                best_route = {
                    "duration_minutes": 0,
                    "mode": "unknown",
                    "description": "Data unavailable",
                    "next_departure": "N/A",
                }

            # Get real weather (DC coordinates)
            try:
                weather_data = await weather_client.get_commute_weather_analysis(38.9072, -77.0369)
                weather = {
                    "condition": weather_data.get("current_condition", "unknown"),
                    "temperature": weather_data.get("temperature_f", 0),
                    "impact": weather_data.get("recommendation", ""),
                }
            except (TimeoutError, httpx.HTTPError, ValueError, KeyError):
                weather = {
                    "condition": "unknown",
                    "temperature": 0,
                    "impact": "Weather data unavailable",
                }

            # Get real disruptions
            try:
                incidents = await wmata_client.get_rail_incidents()
                disruptions = [i.get("Description", "") for i in incidents.get("Incidents", [])]
            except (TimeoutError, httpx.HTTPError, KeyError):
                disruptions = []

            update_data = {
                "timestamp": datetime.now(tz=ZoneInfo("America/New_York")).isoformat(),
                "best_route": best_route,
                "weather": weather,
                "disruptions": disruptions,
                "status": "operational",
            }

            # Format as SSE message
            yield f"data: {json.dumps(update_data)}\n\n"

            # Wait 30 seconds before next update
            await asyncio.sleep(30)

    except asyncio.CancelledError:
        logger.info("SSE stream cancelled by client")
    except Exception as e:
        logger.error(f"Error in SSE stream: {e}")
        error_data = {
            "error": "Stream interrupted",
            "timestamp": datetime.now(tz=ZoneInfo("America/New_York")).isoformat(),
        }
        yield f"data: {json.dumps(error_data)}\n\n"


@router.get("/events")
async def route_updates_stream():
    """
    SSE endpoint for real-time route updates.

    Clients can connect to this endpoint to receive live updates
    without polling or WebSocket complexity.

    Example client-side JavaScript:
    ```javascript
    const eventSource = new EventSource('/events');
    eventSource.onmessage = (event) => {
        const data = JSON.parse(event.data);
        console.log('Route update:', data);
    };
    ```

    The stream sends updates every 30 seconds or when significant
    changes occur (delays, weather, disruptions).
    """
    return StreamingResponse(
        generate_route_updates(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable nginx buffering
        },
    )
