"""Live WMATA alerts, split into those that touch a planned trip and those that do not."""

from __future__ import annotations

import logging

from src.services.incident_relevance import (
    NOT_ON_ROUTE,
    UNKNOWN,
    Relevance,
    trip_stations,
    wmata_path_fn,
)
from src.services.incident_relevance import classify as classify_incident
from src.services.line_network import LINE_NAMES, LineNetwork

logger = logging.getLogger(__name__)


async def trip_incidents(
    plan: dict, net: LineNetwork, wmata_client
) -> tuple[list[dict], list[dict]]:
    """(alerts on or possibly on the trip, alerts elsewhere) for a plan from LineNetwork.

    Each entry carries `relevance` and `relevance_reason`. Alerts that name no stations, or whose
    stretch cannot be looked up, count as on the trip: they cannot be ruled out.
    """
    lines = list(dict.fromkeys(plan["lines"]))
    path_fn = wmata_path_fn(wmata_client, net)
    try:
        on_trip: set[str] | None = await trip_stations(plan, net, path_fn)
    except Exception as e:  # without the trip's stations every alert stays "unknown"
        logger.warning(f"Could not resolve the trip's stations: {e}")
        on_trip = None

    relevant: list[dict] = []
    elsewhere: list[dict] = []
    seen: set[str] = set()
    for code in lines:
        line_status = await wmata_client.check_line_status(code)
        for inc in line_status.get("incidents", []):
            text = inc.get("description") or ""
            if text in seen:
                continue
            seen.add(text)
            if on_trip is None:
                rel = Relevance(UNKNOWN, "trip stations unavailable")
            else:
                rel = await classify_incident(text, [code], plan, on_trip, net, path_fn)
            entry = {
                "line": LINE_NAMES[code],
                **inc,
                "relevance": rel.verdict,
                "relevance_reason": rel.reason,
            }
            (elsewhere if rel.verdict == NOT_ON_ROUTE else relevant).append(entry)
    return relevant, elsewhere
