"""Arrival time-based scheduling calculator.

Instead of "Leave at 7:30 AM", users specify:
- "Arrive at work by 8:30 AM"
- "Arrive home by 6:00 PM"

The system calculates backwards to determine when to leave.
"""

import logging
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from src.config import settings

logger = logging.getLogger(__name__)


class ArrivalTimeCalculator:
    """
    Calculate departure times based on desired arrival time.

    Takes into account:
    - Route duration (from Mapbox/WMATA)
    - Weather delays (weather penalty)
    - Traffic conditions (real-time)
    - Buffer time for safety
    - Walking time to/from stations
    - Waiting time for next train
    """

    def __init__(self):
        self.default_buffer_minutes = 5  # Safety margin

    async def calculate_departure_time(
        self,
        origin: str,
        destination: str,
        desired_arrival_time: str | datetime,
        route_type: str | None = None,
        include_buffer: bool = True,
    ) -> dict[str, Any]:
        """
        Calculate when to leave to arrive by desired time.

        Args:
            origin: Starting location
            destination: Ending location
            desired_arrival_time: Target arrival time (string "HH:MM" or datetime)
            route_type: Specific route type to use (metro, drive, bike), or None for best
            include_buffer: Whether to include buffer time for safety

        Returns:
            Dict with departure time, route details, and reasoning
        """
        logger.info(
            f"Calculating departure time to arrive at {destination} by {desired_arrival_time}"
        )

        # Parse desired arrival time
        arrival_dt = self._parse_time_to_datetime(desired_arrival_time)

        # Get route information with real-time data
        route_info = await self._get_route_info(origin, destination, route_type, arrival_dt)

        # Calculate total time needed
        total_minutes_needed = route_info["total_duration_minutes"]

        # Add buffer time if requested
        buffer_minutes = self.default_buffer_minutes if include_buffer else 0
        total_with_buffer = total_minutes_needed + buffer_minutes

        # Calculate departure time
        departure_time = arrival_dt - timedelta(minutes=total_with_buffer)

        # Build recommendation
        return {
            "desired_arrival_time": arrival_dt.strftime("%I:%M %p"),
            "recommended_departure_time": departure_time.strftime("%I:%M %p"),
            "departure_datetime": departure_time.isoformat(),
            "total_travel_time_minutes": total_minutes_needed,
            "buffer_minutes": buffer_minutes,
            "total_time_with_buffer": total_with_buffer,
            "route_type": route_info["route_type"],
            "route_details": route_info["route_details"],
            "weather_impact": route_info["weather_impact"],
            "traffic_impact": route_info.get("traffic_impact"),
            "reasoning": self._generate_reasoning(
                route_info, total_minutes_needed, buffer_minutes, departure_time
            ),
            "confidence": route_info["confidence"],
        }

    async def calculate_multiple_departure_options(
        self,
        origin: str,
        destination: str,
        desired_arrival_time: str | datetime,
    ) -> dict[str, Any]:
        """
        Calculate departure times for all available route types.

        Useful for showing user all options:
        - "Leave at 7:45 AM (Metro) to arrive by 8:30 AM"
        - "Leave at 8:00 AM (Drive) to arrive by 8:30 AM"
        - "Leave at 7:50 AM (Bike+Metro) to arrive by 8:30 AM"

        Args:
            origin: Starting location
            destination: Ending location
            desired_arrival_time: Target arrival time

        Returns:
            Dict with options for each route type
        """
        logger.info(f"Calculating all departure options for arrival at {desired_arrival_time}")

        arrival_dt = self._parse_time_to_datetime(desired_arrival_time)

        # Calculate for each route type
        route_types = ["metro", "drive", "bike"]
        options = []

        for route_type in route_types:
            try:
                option = await self.calculate_departure_time(
                    origin=origin,
                    destination=destination,
                    desired_arrival_time=arrival_dt,
                    route_type=route_type,
                    include_buffer=True,
                )
                options.append(option)
            except Exception as e:
                logger.warning(f"Could not calculate {route_type} option: {e}")

        # Sort by departure time (latest first = most flexibility)
        options.sort(key=lambda x: x["departure_datetime"], reverse=True)

        return {
            "desired_arrival_time": arrival_dt.strftime("%I:%M %p"),
            "options": options,
            "recommended_option": options[0] if options else None,
        }

    async def _get_route_info(
        self,
        origin: str,
        destination: str,
        route_type: str | None,
        arrival_time: datetime,
    ) -> dict[str, Any]:
        """
        Get comprehensive route information with real-time data.

        Args:
            origin: Starting location
            destination: Ending location
            route_type: Specific route type or None for best
            arrival_time: Target arrival time

        Returns:
            Route information including duration and conditions
        """
        from src.services.mapping import mapping_client
        from src.services.weather import weather_client

        # Get weather conditions
        coords = await mapping_client.geocode(origin)
        weather_impact = {}
        weather_penalty = 1.0

        if coords:
            lat, lon = coords
            try:
                weather_analysis = await weather_client.get_commute_weather_analysis(
                    lat=lat, lon=lon, commute_duration_minutes=45
                )
                weather_impact = weather_analysis
                weather_penalty = weather_analysis.get("weather_penalty", 1.0)
            except Exception as e:
                logger.warning(f"Could not get weather: {e}")

        # Determine best route type if not specified
        if not route_type:
            route_type = await self._determine_best_route_type(weather_impact)

        # Get route details based on type
        if route_type == "metro":
            route_details = await self._get_metro_route_details(origin, destination)
        elif route_type == "drive":
            route_details = await self._get_driving_route_details(origin, destination, arrival_time)
        elif route_type == "bike":
            route_details = await self._get_bike_route_details(origin, destination)
        else:
            # Default to metro
            route_details = await self._get_metro_route_details(origin, destination)

        # Apply weather penalty to duration
        base_duration = route_details["duration_minutes"]
        adjusted_duration = base_duration * weather_penalty

        return {
            "route_type": route_type,
            "route_details": route_details,
            "base_duration_minutes": base_duration,
            "total_duration_minutes": int(adjusted_duration),
            "weather_impact": weather_impact,
            "weather_penalty": weather_penalty,
            "traffic_impact": route_details.get("traffic_impact"),
            "confidence": self._calculate_confidence(route_details, weather_penalty),
        }

    async def _get_metro_route_details(self, origin: str, destination: str) -> dict[str, Any]:
        """Get Metro route details with real WMATA data."""
        from src.services.wmata_helpers import arlington_reston_helper

        try:
            # Get next train info
            next_train = await arlington_reston_helper.get_next_departure_time("Pentagon City")

            # Get route path
            route = await arlington_reston_helper.get_route_details(
                from_station="Pentagon City",
                to_station="Wiehle-Reston East",
            )

            # Estimate durations
            walk_to_station_minutes = 10  # User's walk to Pentagon City
            wait_minutes = (
                int(next_train.get("minutes", 5)) if next_train.get("minutes", "").isdigit() else 5
            )
            metro_ride_minutes = route.get("estimated_time_minutes", 30)

            total_duration = walk_to_station_minutes + wait_minutes + metro_ride_minutes

            return {
                "mode": "metro",
                "duration_minutes": total_duration,
                "segments": [
                    {
                        "type": "walk",
                        "duration": walk_to_station_minutes,
                        "description": "Walk to Pentagon City",
                    },
                    {
                        "type": "wait",
                        "duration": wait_minutes,
                        "description": "Wait for Silver Line",
                    },
                    {
                        "type": "metro",
                        "duration": metro_ride_minutes,
                        "description": "Silver Line to Reston",
                    },
                ],
                "next_train_minutes": wait_minutes,
            }

        except Exception as e:
            logger.warning(f"Error getting Metro details, using estimate: {e}")
            return {
                "mode": "metro",
                "duration_minutes": 45,
                "segments": [],
                "next_train_minutes": 5,
            }

    async def _get_driving_route_details(
        self, origin: str, destination: str, arrival_time: datetime
    ) -> dict[str, Any]:
        """Get driving route details with real-time traffic."""
        from src.services.mapping import TravelMode, mapping_client

        try:
            route = await mapping_client.get_directions(
                origin=origin,
                destination=destination,
                mode=TravelMode.DRIVING,
                departure_time=arrival_time.isoformat(),
            )

            duration = route.get("duration_in_traffic_minutes") or route.get("duration_minutes", 30)
            traffic = route.get("traffic", {})

            return {
                "mode": "drive",
                "duration_minutes": int(duration),
                "distance_miles": route.get("distance_miles", 0),
                "traffic_impact": traffic.get("status", "unknown") if traffic else "unknown",
                "traffic_details": traffic.get("details", {}) if traffic else {},
            }

        except Exception as e:
            logger.warning(f"Error getting driving details, using estimate: {e}")
            return {
                "mode": "drive",
                "duration_minutes": 30,
                "traffic_impact": "unknown",
            }

    async def _get_bike_route_details(self, origin: str, destination: str) -> dict[str, Any]:
        """Get bike route details."""
        from src.services.mapping import TravelMode, mapping_client

        try:
            route = await mapping_client.get_directions(
                origin=origin,
                destination=destination,
                mode=TravelMode.BICYCLING,
            )

            return {
                "mode": "bike",
                "duration_minutes": int(route.get("duration_minutes", 60)),
                "distance_miles": route.get("distance_miles", 0),
            }

        except Exception as e:
            logger.warning(f"Error getting bike details, using estimate: {e}")
            return {
                "mode": "bike",
                "duration_minutes": 60,
            }

    async def _determine_best_route_type(self, weather_impact: dict[str, Any]) -> str:
        """
        Determine best route type based on weather and other conditions.

        Args:
            weather_impact: Weather analysis

        Returns:
            Best route type (metro, drive, bike)
        """
        # Check bike suitability
        bike_impact = weather_impact.get("bike_impact", {})
        bike_status = bike_impact.get("status", "unknown")

        # If bike is excellent, prefer it (user has personal bike)
        if bike_status == "excellent" and settings.has_personal_bike:
            return "bike"

        # If bike is not recommended, use Metro
        if bike_status in ["not_recommended", "poor"]:
            return "metro"

        # Check Metro delays
        metro_impact = weather_impact.get("metro_impact", {})
        metro_impact.get("status", "unknown")

        # Default to Metro (most reliable for this commute)
        return "metro"

    def _calculate_confidence(self, route_details: dict[str, Any], weather_penalty: float) -> str:
        """
        Calculate confidence level in the time estimate.

        Args:
            route_details: Route information
            weather_penalty: Weather adjustment factor

        Returns:
            Confidence level (high, medium, low)
        """
        # High confidence: metro in good weather
        if route_details["mode"] == "metro" and weather_penalty <= 1.1:
            return "high"

        # Medium confidence: metro in bad weather, or drive in light traffic
        if route_details["mode"] == "metro":
            return "medium"

        traffic = route_details.get("traffic_impact", "unknown")
        if route_details["mode"] == "drive" and traffic in ["low", "unknown"]:
            return "medium"

        # Low confidence: drive in heavy traffic, bike in bad weather
        return "low"

    def _generate_reasoning(
        self,
        route_info: dict[str, Any],
        total_minutes: int,
        buffer_minutes: int,
        departure_time: datetime,
    ) -> str:
        """
        Generate human-readable reasoning for the recommendation.

        Args:
            route_info: Route information
            total_minutes: Total travel time
            buffer_minutes: Buffer time added
            departure_time: Recommended departure time

        Returns:
            Reasoning string
        """
        mode = route_info["route_type"]
        weather_penalty = route_info["weather_penalty"]

        # Build reasoning
        parts = []

        # Base duration
        base = route_info["base_duration_minutes"]
        parts.append(f"{mode.capitalize()} typically takes {base} min")

        # Weather impact
        if weather_penalty > 1.1:
            weather_cond = route_info["weather_impact"].get("current_condition", "unknown")
            delay = int((weather_penalty - 1.0) * base)
            parts.append(f"+{delay} min for {weather_cond} weather")

        # Traffic impact (for driving)
        if mode == "drive":
            traffic = route_info.get("traffic_impact", "unknown")
            if traffic != "unknown":
                parts.append(f"({traffic} traffic)")

        # Buffer
        if buffer_minutes > 0:
            parts.append(f"+{buffer_minutes} min buffer")

        # Confidence
        confidence = route_info["confidence"]
        if confidence == "low":
            parts.append("⚠️ Low confidence - add extra time")

        return ". ".join(parts) + "."

    def _parse_time_to_datetime(self, time_input: str | datetime) -> datetime:
        """
        Parse time input to datetime.

        Args:
            time_input: Either "HH:MM" string or datetime object

        Returns:
            datetime object (today with specified time)
        """
        if isinstance(time_input, datetime):
            return time_input

        # Parse "HH:MM" format
        try:
            time_parts = time_input.split(":")
            hour = int(time_parts[0])
            minute = int(time_parts[1])

            # Use today's date with specified time
            now = datetime.now(tz=ZoneInfo("America/New_York"))
            target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)

            # If time is in the past, assume tomorrow
            if target < now:
                target = target + timedelta(days=1)

            return target

        except (ValueError, IndexError) as e:
            logger.error(f"Invalid time format '{time_input}': {e}")
            raise ValueError(
                f"Time must be in 'HH:MM' format or datetime object, got: {time_input}"
            ) from e


# Global arrival time calculator instance
arrival_time_calculator = ArrivalTimeCalculator()
