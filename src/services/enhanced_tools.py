"""Enhanced tools for agentic LLM following Single Responsibility Principle.

Each tool does ONE thing well and is composable with other tools.
This allows the LLM to make more granular decisions.
"""

import logging
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from src.config import settings

logger = logging.getLogger(__name__)


# =============================================================================
# 1. SPLIT TRANSIT TOOLS BY LINE (More specific than generic transit delays)
# =============================================================================


async def get_metro_status(line: str = "Silver") -> dict[str, Any]:
    """
    Get status for a specific Metro line.

    More specific than get_transit_delays() - focuses on one line.

    Args:
        line: Metro line name (Silver, Blue, Orange, Red, Green, Yellow)

    Returns:
        Line-specific status including delays, incidents, next trains
    """
    logger.info(f"Tool: get_metro_status(line={line})")

    from src.services.wmata import LINE_CODES, wmata_client

    try:
        # Map line name to code
        line_code = LINE_CODES.get(line.lower())
        if not line_code:
            return {"error": f"Unknown line: {line}"}

        # Get status for this specific line
        status = await wmata_client.check_line_status(line_code)

        return {
            "line": line,
            "status": status.get("status", "unknown"),
            "has_delays": status.get("status") == "delays",
            "incident_count": status.get("incident_count", 0),
            "incidents": status.get("incidents", []),
            "timestamp": datetime.now(tz=ZoneInfo("America/New_York")).isoformat(),
        }

    except Exception as e:
        logger.error(f"Error getting {line} Line status: {e}")
        return {"error": str(e), "line": line}


async def get_bus_status(route: str) -> dict[str, Any]:
    """
    Get status for a specific bus route.

    Args:
        route: Bus route number (e.g., "38B", "16Y")

    Returns:
        Route-specific status including delays and next arrivals
    """
    logger.info(f"Tool: get_bus_status(route={route})")

    from src.services.wmata import wmata_client

    try:
        incidents_data = await wmata_client.get_bus_incidents()
        incidents = incidents_data.get("BusIncidents", [])
        route_incidents = [inc for inc in incidents if route in inc.get("RoutesAffected", [])]
        return {
            "route": route,
            "status": "disrupted" if route_incidents else "normal",
            "incidents": [
                {"description": inc.get("Description", ""), "type": inc.get("IncidentType", "")}
                for inc in route_incidents
            ],
        }
    except Exception as e:
        logger.warning(f"Bus incidents API unavailable: {e}")
        return {
            "route": route,
            "status": "unknown",
            "note": "Bus status unavailable",
        }


# =============================================================================
# 2. LOCATION-AWARE TOOLS
# =============================================================================


async def get_nearest_metro_station(location: str) -> dict[str, Any]:
    """
    Find the nearest Metro station to a location.

    Args:
        location: Address or location name

    Returns:
        Nearest station with distance and walking time
    """
    logger.info(f"Tool: get_nearest_metro_station(location={location})")

    from src.services.mapping import mapping_client
    from src.services.wmata import wmata_client

    try:
        # Geocode the location
        coords = await mapping_client.geocode(location)
        if not coords:
            return {"error": f"Could not geocode location: {location}"}

        lat, lon = coords

        # Get all stations
        stations_data = await wmata_client.get_all_stations()
        stations = stations_data.get("Stations", [])

        if not stations:
            return {"error": "No stations found"}

        # Calculate distance to each station
        def haversine_distance(lat1, lon1, lat2, lon2):
            """Calculate distance in miles using Haversine formula."""
            from math import atan2, cos, radians, sin, sqrt

            R = 3959  # Earth radius in miles

            lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
            dlat = lat2 - lat1
            dlon = lon2 - lon1

            a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
            c = 2 * atan2(sqrt(a), sqrt(1 - a))

            return R * c

        # Find nearest
        nearest = None
        min_distance = float("inf")

        for station in stations:
            station_lat = station.get("Lat", 0)
            station_lon = station.get("Lon", 0)

            if station_lat and station_lon:
                distance = haversine_distance(lat, lon, station_lat, station_lon)
                if distance < min_distance:
                    min_distance = distance
                    nearest = station

        if not nearest:
            return {"error": "Could not find nearest station"}

        # Calculate walking time using user's custom speed
        walking_minutes = min_distance * settings.walking_speed_min_per_mile

        return {
            "station_name": nearest.get("Name"),
            "station_code": nearest.get("Code"),
            "distance_miles": round(min_distance, 2),
            "walking_minutes": round(walking_minutes, 1),
            "lines_served": nearest.get("LineCode1", "") + nearest.get("LineCode2", ""),
        }

    except Exception as e:
        logger.error(f"Error finding nearest station: {e}")
        return {"error": str(e)}


async def get_bike_parking_availability(station: str) -> dict[str, Any]:
    """
    Get bike parking availability at a Metro station.

    For personal bike users - check if there's space to lock your bike.

    Args:
        station: Station name (e.g., "Pentagon City", "Rosslyn")

    Returns:
        Bike parking information
    """
    logger.info(f"Tool: get_bike_parking_availability(station={station})")

    from src.services.wmata import STATION_CODES, wmata_client

    try:
        # Get station code
        station_code = STATION_CODES.get(station.lower().replace(" ", "_").replace("-", "_"))

        if not station_code:
            # Try to find station by name
            stations_data = await wmata_client.get_all_stations()
            stations = stations_data.get("Stations", [])

            matching = [s for s in stations if station.lower() in s.get("Name", "").lower()]
            if matching:
                station_code = matching[0].get("Code")
            else:
                return {"error": f"Station not found: {station}"}

        # TODO: WMATA doesn't provide real-time bike parking availability
        # For now, return static capacity information
        # In production, could integrate with BikeArlington or similar
        return {
            "station": station,
            "station_code": station_code,
            "has_bike_racks": True,
            "capacity": "Available",  # Most DC Metro stations have bike racks
            "notes": "WMATA stations have bike racks; capacity varies by station",
            "alternative": "Consider using bike locker if available (requires permit)",
        }

    except Exception as e:
        logger.error(f"Error getting bike parking info: {e}")
        return {"error": str(e)}


async def get_car_parking_availability(location: str) -> dict[str, Any]:
    """
    Get car parking availability near a location.

    Args:
        location: Location name or address

    Returns:
        Parking availability and costs
    """
    logger.info(f"Tool: get_car_parking_availability(location={location})")

    # TODO: Integrate with parking API (ParkWhiz, SpotHero, etc.)
    # For now, return Metro parking info for known stations
    return {
        "location": location,
        "available": True,
        "note": "Metro parking availability not yet integrated",
        "suggestion": "Check WMATA website for parking rates and availability",
    }


# =============================================================================
# 3. TIME-AWARE TOOLS
# =============================================================================


async def get_traffic_forecast(route: str, departure_time: datetime) -> dict[str, Any]:
    """
    Get traffic forecast for a specific route and time.

    Predicts future traffic conditions (not just current).

    Args:
        route: Route description (e.g., "I-66 West", "South Arlington to Reston")
        departure_time: When you plan to depart

    Returns:
        Predicted traffic conditions
    """
    logger.info(f"Tool: get_traffic_forecast(route={route}, time={departure_time})")

    from src.services.mapping import TravelMode, mapping_client

    try:
        # For DC routes, parse origin and destination
        if "to" in route.lower():
            parts = route.split(" to ")
            if len(parts) == 2:
                origin, destination = parts[0].strip(), parts[1].strip()

                # Get driving route with departure time for traffic prediction
                coords_origin = await mapping_client.geocode(origin)
                coords_dest = await mapping_client.geocode(destination)

                if coords_origin and coords_dest:
                    route_data = await mapping_client.get_directions(
                        origin=coords_origin,
                        destination=coords_dest,
                        mode=TravelMode.DRIVING,
                        departure_time=departure_time.isoformat(),
                    )

                    traffic = route_data.get("traffic", {})

                    return {
                        "route": route,
                        "departure_time": departure_time.strftime("%I:%M %p"),
                        "predicted_duration_minutes": route_data.get("duration_in_traffic_minutes"),
                        "normal_duration_minutes": route_data.get("duration_minutes"),
                        "traffic_status": traffic.get("status", "unknown")
                        if traffic
                        else "unknown",
                        "congestion_details": traffic.get("details", {}) if traffic else {},
                        "delay_minutes": (
                            route_data.get("duration_in_traffic_minutes", 0)
                            - route_data.get("duration_minutes", 0)
                        ),
                    }

        # Fallback for highway-specific queries
        return {
            "route": route,
            "departure_time": departure_time.strftime("%I:%M %p"),
            "note": "Traffic forecast requires origin and destination",
        }

    except Exception as e:
        logger.error(f"Error getting traffic forecast: {e}")
        return {"error": str(e)}


async def get_metro_crowding(line: str, time: datetime) -> dict[str, Any]:
    """
    Get predicted Metro crowding for a line at a specific time.

    Helps decide whether to avoid rush hour or find less crowded alternatives.

    Args:
        line: Metro line (Silver, Blue, etc.)
        time: Departure time

    Returns:
        Crowding prediction
    """
    logger.info(f"Tool: get_metro_crowding(line={line}, time={time})")

    # Determine rush hour periods
    hour = time.hour
    weekday = time.weekday()  # 0=Monday, 6=Sunday

    # Weekend vs weekday
    if weekday >= 5:  # Saturday or Sunday
        crowding_level = "low"
        notes = "Weekend service - less crowded"
    # Weekday rush hours
    elif (7 <= hour <= 9) or (16 <= hour <= 19):
        crowding_level = "high"
        notes = "Rush hour - expect crowded trains"
    elif (6 <= hour < 7) or (9 < hour < 16):
        crowding_level = "medium"
        notes = "Off-peak hours - moderate crowding"
    else:
        crowding_level = "low"
        notes = "Late/early hours - minimal crowding"

    return {
        "line": line,
        "time": time.strftime("%I:%M %p"),
        "crowding_level": crowding_level,
        "notes": notes,
        "recommendation": (
            "Consider alternate departure time or route"
            if crowding_level == "high"
            else "Good time to travel"
        ),
    }


# =============================================================================
# 4. PERSONALIZATION TOOLS
# =============================================================================


async def get_user_walking_speed() -> dict[str, Any]:
    """
    Get user's personalized walking speed.

    Returns the user's actual pace (14-17 min/mile) vs default estimates.

    Returns:
        Walking speed information
    """
    logger.info("Tool: get_user_walking_speed()")

    return {
        "min_per_mile": settings.walking_speed_min_per_mile,
        "mph": round(60.0 / settings.walking_speed_min_per_mile, 2),
        "pace_description": "Faster than Google Maps default (20 min/mile)",
        "use_case": "All walking time estimates use this custom speed",
    }


async def get_user_preferences() -> dict[str, Any]:
    """
    Get user's routing preferences.

    Returns:
        User preferences for route selection
    """
    logger.info("Tool: get_user_preferences()")

    return {
        "preferred_modes": settings.preferred_modes,
        "avoid_modes": settings.avoid_modes,
        "max_commute_time_minutes": settings.max_commute_time_minutes,
        "has_personal_bike": settings.has_personal_bike,
        "walking_speed_min_per_mile": settings.walking_speed_min_per_mile,
        "commute_buffer_minutes": settings.commute_buffer_minutes,
    }


async def get_historical_route_performance(
    route_type: str | None = None,
    origin: str | None = None,
    destination: str | None = None,
    days: int = 90,
) -> dict[str, Any]:
    """
    Get historical performance data for routes.

    This enables learning from past choices:
    - How accurate were travel time estimates?
    - Did user actually take this route?
    - Were there issues encountered?
    - What was user satisfaction?

    Args:
        route_type: Route type to filter (e.g., "metro", "bike+metro")
        origin: Origin address to filter
        destination: Destination address to filter
        days: Number of days of history to analyze (default: 90)

    Returns:
        Historical performance metrics including duration accuracy and ratings
    """
    logger.info(
        f"Tool: get_historical_route_performance(type={route_type}, "
        f"origin={origin}, dest={destination}, days={days})"
    )

    try:
        from src.services.database import get_db_session
        from src.services.history import RouteHistoryRepository
        from src.services.recommendation import RouteRecommendationRepository

        async with get_db_session() as session:
            # Get prediction accuracy stats (new!)
            prediction_stats = await RouteRecommendationRepository.get_prediction_accuracy_stats(
                session=session,
                route_type=route_type,
                days=days,
            )

            # Get recommendation adherence (new!)
            adherence_stats = (
                await RouteRecommendationRepository.get_recommendation_adherence_stats(
                    session=session,
                    days=days,
                )
            )

            # Get historical performance (existing)
            history_stats = await RouteHistoryRepository.get_historical_performance(
                session=session,
                route_type=route_type,
                origin=origin,
                destination=destination,
                days=days,
            )

            # Check if we have any data
            has_prediction_data = prediction_stats.get("total_routes", 0) > 0
            has_history_data = history_stats.get("total_routes", 0) > 0
            has_adherence_data = adherence_stats.get("total_recommendations", 0) > 0

            if not (has_prediction_data or has_history_data):
                return {
                    "has_data": False,
                    "message": "No historical data available for these criteria",
                    "suggestion": "Take some routes and confirm arrival times to build up history!",
                }

            response = {
                "has_data": True,
                "days_analyzed": days,
            }

            # Prediction accuracy (most important!)
            if has_prediction_data:
                response["prediction_accuracy"] = {
                    "total_routes_with_predictions": prediction_stats["total_routes"],
                    "avg_error_minutes": prediction_stats["avg_prediction_error_minutes"],
                    "on_time_percentage": prediction_stats["on_time_percentage"],
                    "interpretation": prediction_stats["interpretation"],
                    "adjustment_needed": prediction_stats["adjustment_suggestion"],
                }

            # Recommendation adherence
            if has_adherence_data:
                response["recommendation_adherence"] = {
                    "total_recommendations": adherence_stats["total_recommendations"],
                    "followed": adherence_stats["followed"],
                    "adherence_rate": adherence_stats["adherence_rate"],
                    "interpretation": (
                        "User trusts recommendations"
                        if adherence_stats["adherence_rate"] > 80
                        else "User sometimes chooses alternatives"
                    ),
                }

                # Include by route type if available
                if "by_route_type" in adherence_stats:
                    response["recommendation_adherence"]["by_route_type"] = adherence_stats[
                        "by_route_type"
                    ]

            # Historical performance (existing)
            if has_history_data:
                response["historical_routes"] = {
                    "total_routes": history_stats["total_routes"],
                }

                if "duration" in history_stats:
                    dur = history_stats["duration"]
                    response["historical_routes"]["duration"] = {
                        "avg_actual_minutes": round(dur["avg_actual_minutes"], 1),
                        "avg_predicted_minutes": round(dur["avg_predicted_minutes"], 1),
                    }

                if "ratings" in history_stats:
                    rat = history_stats["ratings"]
                    response["historical_routes"]["ratings"] = {
                        "average_rating": round(rat["average_rating"], 1),
                        "interpretation": (
                            "Highly rated"
                            if rat["average_rating"] >= 4
                            else "Mixed reviews"
                            if rat["average_rating"] >= 3
                            else "Low satisfaction"
                        ),
                    }

            return response

    except Exception as e:
        logger.error(f"Error fetching historical performance: {e}")
        return {
            "has_data": False,
            "error": str(e),
            "message": "Failed to retrieve historical data",
        }


async def get_commute_patterns(
    day_of_week: str,
    weather_condition: str | None = None,
) -> dict[str, Any]:
    """
    Get historical commute patterns for a specific day and weather condition.

    Use this to understand how this commute has typically performed:
    - Is Tuesday worse than Monday for duration?
    - Does rain add 8 minutes on average?
    - Are predictions accurate on rainy days?

    Args:
        day_of_week: Day name ("Monday", "Tuesday", etc.)
        weather_condition: Current weather ("rain", "clear", "snow", None)

    Returns:
        Pattern data with avg durations, prediction accuracy, delay probability
    """
    logger.info(f"Tool: get_commute_patterns(day={day_of_week}, weather={weather_condition})")

    try:
        from src.services.commute_patterns import CommutePatternsService
        from src.services.database import get_db_session

        async with get_db_session() as session:
            dow_patterns = await CommutePatternsService.get_day_of_week_patterns(session, days=90)
            weather_patterns = (
                await CommutePatternsService.get_weather_impact_patterns(session, days=90)
                if weather_condition
                else []
            )
            drift = await CommutePatternsService.get_prediction_drift(session, days=14)

        day_pattern = next(
            (p for p in dow_patterns if p.day_name.lower() == day_of_week.lower()),
            None,
        )
        weather_pattern = (
            next(
                (
                    p
                    for p in weather_patterns
                    if p.weather_condition.lower() == weather_condition.lower()
                ),
                None,
            )
            if weather_condition
            else None
        )

        result: dict[str, Any] = {
            "has_data": day_pattern is not None,
            "day_of_week": day_of_week,
        }

        if day_pattern:
            err = day_pattern.avg_prediction_error_minutes
            sign = "+" if err >= 0 else ""
            result["day_patterns"] = {
                "count": day_pattern.count,
                "avg_actual_minutes": round(day_pattern.avg_actual_minutes, 1),
                "avg_predicted_minutes": round(day_pattern.avg_predicted_minutes, 1),
                "avg_error_minutes": round(err, 1),
                "avg_rating": round(day_pattern.avg_user_rating, 1)
                if day_pattern.avg_user_rating
                else None,
                "interpretation": (
                    f"On {day_of_week}s, actual travel is typically "
                    f"{sign}{round(err, 1)} min vs prediction"
                ),
            }

        if weather_pattern:
            result["weather_impact"] = {
                "condition": weather_condition,
                "avg_actual_minutes": round(weather_pattern.avg_actual_minutes, 1),
                "delay_probability_pct": round(weather_pattern.delay_probability * 100, 1),
                "avg_error_minutes": round(weather_pattern.avg_prediction_error_minutes, 1),
                "interpretation": (
                    f"In {weather_condition} conditions, "
                    f"{round(weather_pattern.delay_probability * 100)}% chance of significant delay "
                    f"(avg {weather_pattern.avg_prediction_error_minutes:+.1f} min)"
                ),
            }

        if drift.data_points >= 5 and drift.trend != "stable":
            result["prediction_trend"] = {
                "direction": drift.trend,
                "change_minutes": round(drift.week_over_week_error_change, 2),
            }

        return result

    except Exception as e:
        logger.error(f"Error fetching commute patterns: {e}")
        return {"has_data": False, "error": str(e)}


async def get_route_type_accuracy(
    route_type: str,
    days: int = 30,
) -> dict[str, Any]:
    """
    Get historical accuracy data for a specific route type.

    Use before recommending a route to check if predictions have been
    reliable. If metro is consistently underestimated by 8 min,
    the recommendation should account for that.

    Args:
        route_type: Route type string ("metro", "bike+metro", "drive")
        days: Days of history to analyze (default: 30)

    Returns:
        Accuracy stats with on-time percentage and avg error
    """
    logger.info(f"Tool: get_route_type_accuracy(route_type={route_type}, days={days})")

    try:
        from src.services.commute_patterns import CommutePatternsService
        from src.services.database import get_db_session

        async with get_db_session() as session:
            accuracy = await CommutePatternsService.get_route_type_accuracy(
                session, route_type=route_type, days=days
            )

        if accuracy is None:
            return {
                "has_data": False,
                "route_type": route_type,
                "message": f"No history for {route_type} in last {days} days",
            }

        err = accuracy.avg_prediction_error_minutes
        return {
            "has_data": True,
            "route_type": route_type,
            "days_analyzed": days,
            "count": accuracy.count,
            "avg_error_minutes": round(err, 1),
            "on_time_pct": round(accuracy.on_time_pct, 1),
            "avg_rating": round(accuracy.avg_user_rating, 1) if accuracy.avg_user_rating else None,
            "interpretation": (
                f"{route_type} predictions: {round(accuracy.on_time_pct)}% on-time, "
                f"avg error {err:+.1f} min. "
                f"{'Add buffer.' if err > 5 else 'Predictions reliable.'}"
            ),
        }

    except Exception as e:
        logger.error(f"Error fetching route type accuracy: {e}")
        return {"has_data": False, "error": str(e)}


# =============================================================================
# TOOL REGISTRY for LLM Agent
# =============================================================================


def get_enhanced_tools() -> dict[str, Any]:
    """
    Get all enhanced tools for registration with LLM agent.

    Returns:
        Dictionary mapping tool names to functions
    """
    return {
        # Transit tools
        "get_metro_status": get_metro_status,
        "get_bus_status": get_bus_status,
        # Location-aware tools
        "get_nearest_metro_station": get_nearest_metro_station,
        "get_bike_parking_availability": get_bike_parking_availability,
        "get_car_parking_availability": get_car_parking_availability,
        # Time-aware tools
        "get_traffic_forecast": get_traffic_forecast,
        "get_metro_crowding": get_metro_crowding,
        # Personalization tools
        "get_user_walking_speed": get_user_walking_speed,
        "get_user_preferences": get_user_preferences,
        "get_historical_route_performance": get_historical_route_performance,
        # Pattern & time series tools
        "get_commute_patterns": get_commute_patterns,
        "get_route_type_accuracy": get_route_type_accuracy,
    }
