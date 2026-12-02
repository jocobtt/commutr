"""API endpoints for notification testing and interaction (non-SMS)."""

import logging
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import settings
from src.services.bus_finder import BusRouteFinder
from src.services.database import get_db
from src.services.mapping import MappingClient
from src.services.route_metrics import route_metrics_collector
from src.services.station_finder import StationFinder
from src.services.weather import WeatherClient
from src.services.wmata import WMATAClient

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/notifications", tags=["notifications"])


# Request/Response Models
class NotificationOptionsResponse(BaseModel):
    """Response with route options for user selection."""

    notification_id: str
    notification_type: str  # "morning" or "evening"
    generated_at: datetime
    options: list[dict]


class SelectOptionRequest(BaseModel):
    """User selects one of the presented options."""

    notification_id: str
    option_number: int  # 1, 2, or 3


class ArrivalConfirmationRequest(BaseModel):
    """User confirms arrival time."""

    recommendation_id: str
    arrival_time: datetime
    delay_cause: str | None = None
    notes: str | None = None


# Endpoints
@router.get("/test/morning-options")
async def get_test_morning_options(
    departure_time: str | None = None,
    db: AsyncSession = Depends(get_db),
    use_real_data: bool = False,
) -> NotificationOptionsResponse:
    """Generate morning commute options.

    This simulates the morning notification that would be sent via SMS.
    Instead, you can view it in the browser/API and respond via POST.

    Args:
        departure_time: Optional target departure time (HH:MM format)
        db: Database session
        use_real_data: If True, fetch real data from APIs (requires API keys)

    Returns:
        NotificationOptionsResponse with 3 route options

    Example:
        GET /api/v1/notifications/test/morning-options
        GET /api/v1/notifications/test/morning-options?use_real_data=true
    """
    logger.info(f"Generating morning options (use_real_data={use_real_data})")

    from datetime import UTC

    notification_id = f"notif-{datetime.now(UTC).timestamp()}"

    if use_real_data and settings.wmata_api_key and settings.home_address and settings.work_address:
        # Use real data from APIs
        try:
            options = await _generate_real_options(
                origin=settings.home_address,
                destination=settings.work_address,
                departure_time=departure_time,
                db=db,
                notification_id=notification_id,
            )
        except Exception as e:
            logger.error(f"Error generating real options: {e}")
            logger.warning("Falling back to mock data")
            options = _generate_mock_options()
    else:
        # Use mock data
        if not use_real_data:
            logger.info("Using mock data (set use_real_data=true for real APIs)")
        else:
            logger.warning("Missing API keys or addresses - using mock data")
        options = _generate_mock_options()

    return NotificationOptionsResponse(
        notification_id=notification_id,
        notification_type="morning",
        generated_at=datetime.now(ZoneInfo(settings.timezone)),
        options=options,
    )


def _generate_mock_options() -> list[dict]:
    """Generate mock route options for testing."""
    return [
        {
            "option_number": 1,
            "departure_time": "07:45 AM",
            "arrival_time": "08:30 AM",
            "route_type": "metro",
            "duration_minutes": 35,
            "description": "Metro Silver (35 min)",
            "confidence": 0.92,
            "reasoning": "No delays reported, typical rush hour",
            "emoji": "⭐",
        },
        {
            "option_number": 2,
            "departure_time": "08:00 AM",
            "arrival_time": "08:50 AM",
            "route_type": "metro",
            "duration_minutes": 35,
            "description": "Metro Silver (35 min + buffer)",
            "confidence": 0.85,
            "reasoning": "Peak rush hour, added 15 min buffer",
            "emoji": "⚠️",
        },
        {
            "option_number": 3,
            "departure_time": "08:00 AM",
            "arrival_time": "08:45 AM",
            "route_type": "bike+metro",
            "duration_minutes": 40,
            "description": "Bike + Metro (40 min)",
            "confidence": 0.88,
            "reasoning": "Good weather, faster than driving",
            "emoji": "🚴",
        },
        {
            "option_number": 4,
            "departure_time": "07:45 AM",
            "arrival_time": "08:30 AM",
            "route_type": "drive",
            "duration_minutes": 45,
            "description": "Drive directly (45min, 15.0mi, ~$12) (rush hour traffic)",
            "confidence": 0.75,
            "reasoning": "drive 15.0mi in 45min (gas ~$2.25 + parking ~$10.00) - heavy traffic expected",
            "emoji": "🚗⚠️",
            "distance_miles": 15.0,
            "cost_estimate": 12.25,
            "traffic_level": "heavy",
        },
    ]


async def _generate_real_options(
    origin: str,
    destination: str,
    departure_time: str | None,
    db: AsyncSession,
    notification_id: str | None = None,
) -> list[dict]:
    """Generate real route options using actual APIs.

    This calls:
    1. Weather API for current conditions
    2. WMATA API for metro status
    3. LLM Agent to generate intelligent route recommendations
    """
    logger.info(f"Generating real options: {origin} -> {destination}")

    # Start metrics tracking
    start_time = time.time()
    api_calls = {"wmata": 0, "mapbox": 0, "weather": 0}

    # Geocode origin to get coordinates for weather
    mapping_client = MappingClient()
    origin_coords = await mapping_client.geocode(origin)
    api_calls["mapbox"] += 1

    if not origin_coords:
        logger.warning(f"Could not geocode origin: {origin}")
        weather = {"condition": "Unknown", "temperature_f": 50}
    else:
        # Fetch current conditions
        weather_client = WeatherClient(
            api_key=settings.weather_api_key,
            provider=settings.weather_provider,
        )
        try:
            weather_data = await weather_client.get_current_weather(
                origin_coords[0],
                origin_coords[1],
            )
            api_calls["weather"] += 1
            logger.info(f"Weather: {weather_data.condition}, {weather_data.temperature_f}°F")
            weather = {
                "condition": weather_data.condition.value,
                "temperature_f": weather_data.temperature_f,
            }
        except Exception as e:
            logger.warning(f"Could not fetch weather: {e}")
            weather = {"condition": "Unknown", "temperature_f": 50}

    # Geocode destination
    dest_coords = await mapping_client.geocode(destination)
    api_calls["mapbox"] += 1
    if not dest_coords:
        logger.warning(f"Could not geocode destination: {destination}")
        return _generate_mock_options()

    # Find nearby metro stations and calculate complete routes
    station_finder = StationFinder()
    try:
        # Find stations near origin
        nearby_stations = await station_finder.find_nearby_stations(
            coords=origin_coords,
            max_distance_miles=1.5,
            max_results=3,
        )
        logger.info(f"Found {len(nearby_stations)} nearby stations")

        # Calculate complete routes to destination
        complete_routes = await station_finder.calculate_complete_route(
            origin_coords=origin_coords,
            destination_coords=dest_coords,
            origin_stations=nearby_stations,
        )
        logger.info(f"Calculated {len(complete_routes)} complete routes")

        # Get real-time predictions for each origin station
        for route in complete_routes:
            predictions = await station_finder.get_station_predictions(route["code"])
            route["predictions"] = predictions

    except Exception as e:
        logger.warning(f"Could not calculate routes: {e}")
        complete_routes = []

    # Find bus+metro combination routes
    bus_finder = BusRouteFinder()
    bus_metro_routes = []
    try:
        # Find bus routes that connect to metro lines (especially useful for Silver Line)
        bus_metro_options = await bus_finder.find_bus_to_metro_routes(
            origin_coords=origin_coords,
            destination_coords=dest_coords,  # Filter transfers toward destination
            target_metro_lines=["SV", "BL", "OR"],  # Prioritize common lines
            max_bus_stops=3,
            max_transfer_stations=2,
        )
        logger.info(f"Found {len(bus_metro_options)} bus-to-metro transfer options")

        # For each bus+metro option, calculate the full route to destination
        for bus_option in bus_metro_options[:2]:  # Top 2 bus options
            if not bus_option.get("viable"):
                continue

            metro_station = bus_option["metro_station"]
            bus_access_time = bus_option["total_access_time_minutes"]

            # Calculate metro journey from this transfer station to destination
            try:
                # Find destination stations
                dest_stations = await station_finder.find_nearby_stations(
                    coords=dest_coords,
                    max_distance_miles=2.0,
                    max_results=2,
                )

                # Get station-to-station info
                wmata_client = WMATAClient(api_key=settings.wmata_api_key)
                for dest_station in dest_stations:
                    station_info = await wmata_client.get_station_to_station_info(
                        metro_station["code"],
                        dest_station["code"],
                    )
                    api_calls["wmata"] += 1

                    infos = station_info.get("StationToStationInfos", [])
                    if infos:
                        info = infos[0]
                        metro_time = info.get("RailTime", 0)
                        fare = info.get("RailFare", {})

                        # Calculate egress from destination station
                        egress = await station_finder.calculate_station_access(
                            origin_coords=dest_coords,
                            station={
                                "code": dest_station["code"],
                                "name": dest_station["name"],
                                "lat": dest_station["lat"],
                                "lon": dest_station["lon"],
                            },
                        )
                        egress_time = egress.get("recommended_time", 10)

                        bus_metro_routes.append(
                            {
                                "type": "bus+metro",
                                "bus_route": bus_option["bus_route"]["route_id"],
                                "bus_stop": bus_option["bus_stop"]["name"],
                                "transfer_station": metro_station["name"],
                                "transfer_station_code": metro_station["code"],
                                "dest_station": dest_station["name"],
                                "dest_station_code": dest_station["code"],
                                "bus_access_time": bus_access_time,
                                "metro_time": metro_time,
                                "egress_time": egress_time,
                                "total_time": bus_access_time + metro_time + egress_time,
                                "fare_peak": fare.get("PeakTime", 0),
                                "metro_lines": metro_station.get("line_codes", []),
                            },
                        )
                        break  # Use first viable destination station

            except Exception as e:
                logger.warning(f"Could not calculate bus+metro route: {e}")
                continue

    except Exception as e:
        logger.warning(f"Could not find bus routes: {e}")

    logger.info(f"Found {len(bus_metro_routes)} complete bus+metro routes")

    # Check metro status
    wmata_client = WMATAClient(api_key=settings.wmata_api_key)
    try:
        incidents_data = await wmata_client.get_rail_incidents()
        api_calls["wmata"] += 1
        incidents = incidents_data.get("Incidents", [])
        logger.info(f"Metro incidents: {len(incidents)}")
    except Exception as e:
        logger.warning(f"Could not fetch metro status: {e}")
        incidents = []

    # Analyze conditions
    has_rain = weather.get("condition", "").lower() in ["rain", "rainy", "drizzle"]
    has_delays = len(incidents) > 0

    # Get current time in configured timezone (default: America/New_York)
    tz = ZoneInfo(settings.timezone)
    base_time = datetime.now(tz)

    if departure_time:
        try:
            hour, minute = departure_time.split(":")
            base_time = base_time.replace(hour=int(hour), minute=int(minute))
        except Exception as e:
            logger.warning(
                "Invalid departure_time '%s'; using current time instead. Error: %s",
                departure_time,
                e,
            )

    # Generate route options from complete routes
    options = []

    if not complete_routes:
        logger.warning("No complete routes found - falling back to mock data")
        return _generate_mock_options()

    # Build route options from complete routing data
    for i, route in enumerate(complete_routes[:3], 1):  # Top 3 routes
        # Get access information (to origin station)
        access = route.get("access", {})
        access_method = access.get("recommended", "walk")
        access_time = access.get("recommended_time", 0)

        # Get route information (metro journey)
        route_info = route.get("route", {})
        metro_time = route_info.get("metro_time", 30)
        egress_time = route_info.get("egress_time", 10)
        dest_station = route_info.get("dest_station", {})
        metro_distance = route_info.get("metro_distance_miles", 0)
        fare_peak = route_info.get("fare_peak", 0)

        # Get the determined line and transfer info from routing calculation
        primary_line = route_info.get("primary_line")
        requires_transfer = route_info.get("requires_transfer", False)
        transfers = 1 if requires_transfer else 0

        # Default wait time estimate
        wait_minutes = 5

        # Try to get real-time prediction for next train
        # Note: we'd need to pass predictions through the route data
        # For now, use estimated wait

        # Calculate total door-to-door journey time
        total_journey = access_time + wait_minutes + metro_time + egress_time

        # Apply delay adjustments
        if has_delays:
            total_journey += 5
            confidence = 0.80
            emoji = "⚠️"
        else:
            confidence = 0.92
            emoji = "⭐"

        # Adjust confidence based on transfers
        if transfers > 0:
            confidence -= 0.05 * transfers

        # Calculate times
        depart_time = base_time
        arrive_time = depart_time + timedelta(minutes=total_journey)

        # Build description with line and station info
        lines_plan = route_info.get("lines") or []
        transfer_station = route_info.get("transfer_station")
        if len(lines_plan) > 1:
            line_description = " → ".join(lines_plan)
            if transfer_station:
                line_description += f" (change at {transfer_station})"
        else:
            line_description = primary_line if primary_line else "Metro"

        description = (
            f"{access_method.title()} to {route['name']} → "
            f"{line_description} to {dest_station.get('name', 'destination')} "
            f"({int(total_journey)}min, ${fare_peak:.2f})"
        )

        # Build detailed reasoning
        reasoning_parts = [
            f"{access_method} {access_time:.0f}min to {route['name']}",
            f"wait ~{wait_minutes}min for {line_description}",
            f"ride {metro_time}min ({metro_distance:.1f}mi)",
            f"walk {egress_time:.0f}min to destination",
        ]

        reasoning = " → ".join(reasoning_parts)

        # Apply weather adjustments
        if has_rain and access_method == "bike":
            confidence -= 0.10
            emoji = "🌧️"
            reasoning += " (rainy)"

        options.append(
            {
                "option_number": i,
                "departure_time": depart_time.strftime("%-I:%M %p"),
                "arrival_time": arrive_time.strftime("%-I:%M %p"),
                "route_type": f"{access_method}+metro",
                "duration_minutes": int(total_journey),
                "description": description,
                "confidence": round(confidence, 2),
                "reasoning": reasoning,
                "emoji": emoji,
                "origin_station": route.get("code"),
                "origin_station_name": route.get("name"),
                "dest_station": dest_station.get("code"),
                "dest_station_name": dest_station.get("name"),
                "line": primary_line,
                "lines": lines_plan,
                "transfer_station": transfer_station,
                "transfers": transfers,
                "distance_miles": metro_distance,
                "fare_peak": fare_peak,
            },
        )

    # Add bus+metro combination routes to options
    for bus_route in bus_metro_routes:
        total_journey = bus_route["total_time"]

        # Calculate times
        depart_time = base_time
        arrive_time = depart_time + timedelta(minutes=total_journey)

        # Bus+metro gets moderate confidence (more complex routing)
        confidence = 0.85
        emoji = "🚌"

        # Adjust for delays
        if has_delays:
            total_journey += 5
            confidence -= 0.10
            emoji = "⚠️"

        # Build description
        bus_lines = [line for line in bus_route["metro_lines"] if line]
        metro_line = bus_lines[0] if bus_lines else "Metro"
        description = (
            f"Bus {bus_route['bus_route']} to {bus_route['transfer_station']} → "
            f"Line {metro_line} to {bus_route['dest_station']} "
            f"({int(total_journey)}min, ${bus_route['fare_peak']:.2f})"
        )

        # Build reasoning
        reasoning = (
            f"walk + bus to {bus_route['transfer_station']} "
            f"({bus_route['bus_access_time']:.0f}min) → "
            f"metro {bus_route['metro_time']}min → "
            f"walk {bus_route['egress_time']:.0f}min to destination"
        )

        options.append(
            {
                "option_number": len(options) + 1,
                "departure_time": depart_time.strftime("%-I:%M %p"),
                "arrival_time": arrive_time.strftime("%-I:%M %p"),
                "route_type": "bus+metro",
                "duration_minutes": int(total_journey),
                "description": description,
                "confidence": round(confidence, 2),
                "reasoning": reasoning,
                "emoji": emoji,
                "bus_route": bus_route["bus_route"],
                "bus_stop": bus_route["bus_stop"],
                "transfer_station": bus_route["transfer_station_code"],
                "transfer_station_name": bus_route["transfer_station"],
                "dest_station": bus_route["dest_station_code"],
                "dest_station_name": bus_route["dest_station"],
                "line": metro_line,
                "transfers": 1,  # Bus to metro is 1 transfer
                "fare_peak": bus_route["fare_peak"],
            },
        )

    # Add direct driving option as a separate category
    try:
        driving_route = await mapping_client.get_driving_directions(
            origin_coords,
            dest_coords,
        )
        api_calls["mapbox"] += 1

        # Get base driving time
        drive_time_base = driving_route.get("duration_minutes", 30)
        drive_distance = driving_route.get("distance_miles", 15)

        # Use traffic-aware duration if available (Google & Mapbox provide this)
        drive_time = driving_route.get("duration_in_traffic_minutes", drive_time_base)

        # Get traffic info for better assessment
        traffic_info = driving_route.get("traffic", {})
        traffic_status = traffic_info.get("status", "unknown")

        # Determine confidence and emoji based on actual traffic conditions
        current_hour = base_time.hour
        is_rush_hour = (7 <= current_hour <= 9) or (16 <= current_hour <= 19)

        if traffic_status in ["severe", "heavy"]:
            confidence_drive = 0.70
            emoji_drive = "🚗⚠️"
            traffic_note = f" ({traffic_status} traffic)"
        elif traffic_status == "moderate" or is_rush_hour:
            confidence_drive = 0.80
            emoji_drive = "🚗⚠️"
            traffic_note = " (moderate traffic)"
        else:
            confidence_drive = 0.88
            emoji_drive = "🚗"
            traffic_note = ""

        # Calculate times
        depart_time_drive = base_time
        arrive_time_drive = depart_time_drive + timedelta(minutes=drive_time)

        # Estimate driving cost (gas + parking)
        gas_cost = drive_distance * 0.15  # $0.15/mile for gas
        parking_cost = 10.0  # Typical DC parking
        total_cost = gas_cost + parking_cost

        description_drive = (
            f"Drive directly ({int(drive_time)}min, {drive_distance:.1f}mi, "
            f"~${total_cost:.0f}){traffic_note}"
        )

        reasoning_drive = (
            f"drive {drive_distance:.1f}mi in {int(drive_time)}min "
            f"(gas ~${gas_cost:.2f} + parking ~${parking_cost:.0f})"
        )

        # Add traffic context to reasoning
        if traffic_status in ["severe", "heavy"]:
            reasoning_drive += f" - {traffic_status} traffic conditions"
        elif traffic_status == "moderate":
            reasoning_drive += " - moderate traffic"
        elif drive_time > drive_time_base * 1.2:
            reasoning_drive += " - delays expected"

        driving_option = {
            "option_number": 999,  # Placeholder, will be set later
            "departure_time": depart_time_drive.strftime("%-I:%M %p"),
            "arrival_time": arrive_time_drive.strftime("%-I:%M %p"),
            "route_type": "drive",
            "duration_minutes": int(drive_time),
            "description": description_drive,
            "confidence": round(confidence_drive, 2),
            "reasoning": reasoning_drive,
            "emoji": emoji_drive,
            "distance_miles": drive_distance,
            "cost_estimate": total_cost,
            "traffic_level": traffic_status
            if traffic_status != "unknown"
            else ("heavy" if is_rush_hour else "moderate"),
        }

        logger.info(
            f"Added driving option: {int(drive_time)}min, {drive_distance:.1f}mi, "
            f"traffic: {traffic_status}"
        )

    except Exception as e:
        logger.warning(f"Could not calculate driving route: {e}")
        driving_option = None

    # Sort transit options by arrival time (earliest first) then by confidence
    options.sort(key=lambda x: (x["arrival_time"], -x["confidence"]))

    # Filter out suboptimal transit routes (keep only routes within 15% of best time)
    if options:
        best_duration = options[0]["duration_minutes"]
        # Keep routes within 15% of best duration, but always keep at least top 2 options
        filtered_options = []
        for option in options:
            duration = option["duration_minutes"]
            # Keep if within 15% of best, or if it's one of the top 2 options
            if duration <= best_duration * 1.15 or len(filtered_options) < 2:
                filtered_options.append(option)
        options = filtered_options

    # Limit to top 3 transit options
    options = options[:3]

    # Re-number transit options 1-3
    for i, option in enumerate(options, 1):
        option["option_number"] = i

    # Add driving as option 4 if available
    if driving_option:
        driving_option["option_number"] = 4
        options.append(driving_option)

    # Estimate API calls from station_finder operations:
    # - find_nearby_stations (origin): 1 WMATA, 6 Mapbox (3 stations x 2 modes)
    # - calculate_complete_route:
    #   - find_nearby_stations (dest): 1 WMATA, 6 Mapbox
    #   - get_station_to_station_info: ~6 calls (3 origin x 3 dest combinations, not all succeed)
    #   - egress calculations: 6 Mapbox (3 dest stations x 2 modes)
    # - get_station_predictions: 3 WMATA (one per origin station)
    # Total estimate: ~11 WMATA, ~18 Mapbox
    # Note: Actual may be less due to caching and errors
    num_origin_stations = len(nearby_stations)
    num_routes = len(complete_routes)
    api_calls["wmata"] += num_origin_stations * 2 + num_routes * 2  # Rough estimate
    api_calls["mapbox"] += num_origin_stations * 4 + num_routes * 2  # Rough estimate

    # Record metrics if notification_id provided
    if notification_id:
        try:
            metrics = route_metrics_collector.record_request(
                request_id=notification_id,
                origin=origin,
                destination=destination,
                start_time=start_time,
                routes=complete_routes,
                api_calls=api_calls,
            )
            logger.info(f"Recorded metrics: quality_score={metrics.quality_score():.1f}")
        except Exception as e:
            logger.warning(f"Failed to record metrics: {e}")

    return options


@router.post("/select-option")
async def select_option(
    request: SelectOptionRequest,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """User selects one of the presented options.

    This is the web equivalent of replying "2" to an SMS.

    Args:
        request: Option selection with notification_id and option_number
        db: Database session

    Returns:
        Confirmation with selected route details and next steps

    Example:
        POST /api/v1/notifications/select-option
        {
            "notification_id": "test-1234567890",
            "option_number": 2
        }
    """
    logger.info(
        f"User selected option {request.option_number} from notification {request.notification_id}",
    )

    from src.services.database import get_route_recommendation

    rec = await get_route_recommendation(request.notification_id)
    if rec:
        import json as _json

        route_details = _json.loads(rec.route_details_json) if rec.route_details_json else {}
        rec.was_followed = True
        # Ensure the detached recommendation is attached to this session
        await db.merge(rec)
        await db.commit()
        selected = {
            "option_number": request.option_number,
            "departure_time": rec.recommended_departure_time.strftime("%I:%M %p")
            if rec.recommended_departure_time
            else "N/A",
            "route_type": rec.recommended_route_type,
            "description": route_details.get("name", rec.recommended_route_type),
        }
    else:
        selected = {
            "option_number": request.option_number,
            "departure_time": "08:00 AM",
            "route_type": "metro",
            "description": "Metro",
        }

    return {
        "status": "success",
        "message": "Option selected successfully",
        "selected_option": selected,
        "next_steps": {
            "departure_reminder": "You'll get a reminder before departure",
            "arrival_confirmation": "After arrival, confirm your actual arrival time via API or dashboard",
        },
        "reminder_scheduled": True,
        "recommendation_id": request.notification_id,
    }


@router.post("/confirm-arrival")
async def confirm_arrival(
    request: ArrivalConfirmationRequest,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """User confirms actual arrival time.

    This is the web equivalent of replying "9:10" to the SMS arrival confirmation.

    Args:
        request: Arrival confirmation with time and optional delay info
        db: Database session

    Returns:
        Confirmation with prediction accuracy

    Example:
        POST /api/v1/notifications/confirm-arrival
        {
            "recommendation_id": "rec-1234567890",
            "arrival_time": "2025-01-15T08:45:00",
            "delay_cause": "metro_delay",
            "notes": "Signal problems at Rosslyn"
        }
    """
    logger.info(f"User confirmed arrival for recommendation {request.recommendation_id}")

    from src.services.database import get_route_recommendation, save_route_history

    rec = await get_route_recommendation(request.recommendation_id)
    actual_arrival = request.arrival_time
    if rec:
        # Compute predicted arrival as departure time plus predicted duration, if available
        if rec.recommended_departure_time and rec.predicted_duration_minutes is not None:
            predicted_arrival = rec.recommended_departure_time + timedelta(
                minutes=rec.predicted_duration_minutes
            )
            error_minutes = int((actual_arrival - predicted_arrival).total_seconds() / 60)
        else:
            # Fallback if we cannot compute a predicted arrival
            predicted_arrival = actual_arrival
            error_minutes = 0
        await save_route_history(
            {
                "origin": rec.origin,
                "destination": rec.destination,
                "route_type": rec.recommended_route_type,
                "duration_predicted": rec.predicted_duration_minutes,
                "arrival_time": actual_arrival,
                "recommendation_id": rec.id,
                "prediction_error_minutes": error_minutes,
                "tracking_method": "api_confirmation",
            }
        )
    else:
        error_minutes = 0
        predicted_arrival = actual_arrival

    if abs(error_minutes) <= 3:
        accuracy_msg = "Right on time! ⭐"
    elif error_minutes > 0:
        accuracy_msg = f"{abs(error_minutes)} min slower than predicted"
    else:
        accuracy_msg = f"{abs(error_minutes)} min faster than predicted"

    return {
        "status": "success",
        "message": "Arrival confirmed",
        "arrival_time": actual_arrival.strftime("%I:%M %p"),
        "predicted_arrival": predicted_arrival.strftime("%I:%M %p"),
        "actual_arrival": actual_arrival.strftime("%I:%M %p"),
        "prediction_error_minutes": error_minutes,
        "accuracy_message": accuracy_msg,
        "delay_cause": request.delay_cause,
        "notes": request.notes,
    }


@router.get("/pending")
async def get_pending_notifications(
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Get any pending notifications that need user response.

    Useful for checking if there's a notification waiting for selection.

    Returns:
        List of pending notifications (if any)

    Example:
        GET /api/v1/notifications/pending
    """
    logger.info("Fetching pending notifications")

    from src.services.database import get_pending_recommendations

    recs = await get_pending_recommendations(limit=10)
    return {
        "pending_count": len(recs),
        "notifications": [
            {
                "id": r.id,
                "created_at": r.created_at.isoformat(),
                "route_type": r.recommended_route_type,
            }
            for r in recs
        ],
    }


@router.post("/skip")
async def skip_notification(
    notification_id: str,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Skip a notification (don't select any option).

    This is the web equivalent of replying "N" to SMS.

    Args:
        notification_id: ID of notification to skip
        db: Database session

    Returns:
        Confirmation that notification was skipped

    Example:
        POST /api/v1/notifications/skip?notification_id=test-1234567890
    """
    logger.info(f"User skipped notification {notification_id}")

    return {
        "status": "success",
        "message": "Notification skipped",
        "notification_id": notification_id,
    }


@router.get("/history")
async def get_notification_history(
    limit: int = 10,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Get history of all notifications sent and responses.

    Args:
        limit: Maximum number of records to return
        db: Database session

    Returns:
        List of past notifications with user responses

    Example:
        GET /api/v1/notifications/history?limit=20
    """
    logger.info(f"Fetching notification history (limit={limit})")

    from src.services.database import get_recommendation_history

    recs = await get_recommendation_history(limit=limit)
    return {
        "total_count": len(recs),
        "notifications": [
            {
                "id": r.id,
                "created_at": r.created_at.isoformat(),
                "route_type": r.recommended_route_type,
                "was_followed": r.was_followed,
                "notification_method": r.notification_method,
            }
            for r in recs
        ],
    }
