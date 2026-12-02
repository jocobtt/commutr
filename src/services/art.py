"""Arlington Transit (ART) API client for GTFS-realtime data."""

import logging
from datetime import UTC, datetime

import httpx
from google.transit import gtfs_realtime_pb2

from src.config import settings

logger = logging.getLogger(__name__)


class ARTClient:
    """Client for Arlington Transit GTFS-realtime API."""

    BASE_URL = "https://realtime.arlingtontransit.com/gtfsrt"

    def __init__(self, cache_ttl: int | None = None):
        """Initialize ART client.

        Args:
            cache_ttl: Cache TTL in seconds (default from settings)
        """
        self.cache_ttl = cache_ttl or settings.cache_bus_ttl_seconds
        self._client = httpx.AsyncClient(timeout=10.0)

    async def close(self):
        """Close the HTTP client."""
        await self._client.aclose()

    async def get_trip_updates(self) -> dict:
        """Get real-time trip updates (arrivals/departures).

        Returns:
            Dict with trip updates including route predictions
        """
        try:
            url = f"{self.BASE_URL}/trips"
            logger.info(f"Fetching ART trip updates from {url}")

            response = await self._client.get(url)
            response.raise_for_status()

            # Parse GTFS-realtime protobuf
            feed = gtfs_realtime_pb2.FeedMessage()
            feed.ParseFromString(response.content)

            # Convert to dictionary format
            trip_updates = []
            for entity in feed.entity:
                if entity.HasField("trip_update"):
                    trip_update = entity.trip_update
                    vehicle_id = None
                    if trip_update.HasField("vehicle"):
                        vehicle_id = trip_update.vehicle.id

                    trip_info = {
                        "trip_id": trip_update.trip.trip_id,
                        "route_id": trip_update.trip.route_id,
                        "vehicle_id": vehicle_id,
                        "stop_time_updates": [],
                    }

                    for stop_time_update in trip_update.stop_time_update:
                        stop_info = {
                            "stop_id": stop_time_update.stop_id,
                            "stop_sequence": stop_time_update.stop_sequence,
                        }

                        # Add arrival time if available
                        if stop_time_update.HasField("arrival"):
                            stop_info["arrival_time"] = datetime.fromtimestamp(
                                stop_time_update.arrival.time, tz=UTC
                            )
                            if stop_time_update.arrival.HasField("delay"):
                                stop_info["arrival_delay_seconds"] = stop_time_update.arrival.delay

                        # Add departure time if available
                        if stop_time_update.HasField("departure"):
                            stop_info["departure_time"] = datetime.fromtimestamp(
                                stop_time_update.departure.time, tz=UTC
                            )
                            if stop_time_update.departure.HasField("delay"):
                                stop_info["departure_delay_seconds"] = (
                                    stop_time_update.departure.delay
                                )

                        trip_info["stop_time_updates"].append(stop_info)

                    trip_updates.append(trip_info)

            logger.info(f"Retrieved {len(trip_updates)} ART trip updates")
            return {"trip_updates": trip_updates, "timestamp": datetime.now(UTC)}

        except Exception as e:
            logger.error(f"Error fetching ART trip updates: {e}")
            return {"trip_updates": [], "timestamp": datetime.now(UTC)}

    async def get_vehicle_positions(self) -> dict:
        """Get real-time vehicle positions.

        Returns:
            Dict with vehicle positions and status
        """
        try:
            url = f"{self.BASE_URL}/vehicles"
            logger.info(f"Fetching ART vehicle positions from {url}")

            response = await self._client.get(url)
            response.raise_for_status()

            # Parse GTFS-realtime protobuf
            feed = gtfs_realtime_pb2.FeedMessage()
            feed.ParseFromString(response.content)

            # Convert to dictionary format
            vehicles = []
            for entity in feed.entity:
                if entity.HasField("vehicle"):
                    vehicle = entity.vehicle
                    vehicle_info = {
                        "vehicle_id": vehicle.vehicle.id if vehicle.HasField("vehicle") else None,
                        "trip_id": vehicle.trip.trip_id if vehicle.HasField("trip") else None,
                        "route_id": vehicle.trip.route_id if vehicle.HasField("trip") else None,
                    }

                    # Add position if available
                    if vehicle.HasField("position"):
                        pos = vehicle.position
                        bearing = pos.bearing if pos.HasField("bearing") else None
                        speed = pos.speed if pos.HasField("speed") else None

                        vehicle_info["position"] = {
                            "latitude": pos.latitude,
                            "longitude": pos.longitude,
                            "bearing": bearing,
                            "speed": speed,
                        }

                    # Add current stop if available
                    if vehicle.HasField("current_stop_sequence"):
                        vehicle_info["current_stop_sequence"] = vehicle.current_stop_sequence
                    if vehicle.HasField("stop_id"):
                        vehicle_info["current_stop_id"] = vehicle.stop_id

                    # Add status
                    if vehicle.HasField("current_status"):
                        status_map = {
                            0: "INCOMING_AT",
                            1: "STOPPED_AT",
                            2: "IN_TRANSIT_TO",
                        }
                        vehicle_info["status"] = status_map.get(vehicle.current_status, "UNKNOWN")

                    # Add timestamp
                    if vehicle.HasField("timestamp"):
                        vehicle_info["timestamp"] = datetime.fromtimestamp(
                            vehicle.timestamp, tz=UTC
                        )

                    vehicles.append(vehicle_info)

            logger.info(f"Retrieved {len(vehicles)} ART vehicle positions")
            return {"vehicles": vehicles, "timestamp": datetime.now(UTC)}

        except Exception as e:
            logger.error(f"Error fetching ART vehicle positions: {e}")
            return {"vehicles": [], "timestamp": datetime.now(UTC)}

    async def get_predictions_for_stop(self, stop_id: str) -> list[dict]:
        """Get real-time predictions for a specific stop.

        Args:
            stop_id: ART stop ID

        Returns:
            List of predictions with route, arrival time, etc.
        """
        trip_updates = await self.get_trip_updates()
        predictions = []

        now = datetime.now(UTC)

        for trip in trip_updates.get("trip_updates", []):
            for stop_update in trip["stop_time_updates"]:
                if stop_update["stop_id"] == stop_id:
                    # Calculate minutes until arrival
                    if "arrival_time" in stop_update:
                        arrival_time = stop_update["arrival_time"]
                        minutes = int((arrival_time - now).total_seconds() / 60)

                        if minutes >= 0:  # Only future arrivals
                            predictions.append(
                                {
                                    "route_id": trip["route_id"],
                                    "trip_id": trip["trip_id"],
                                    "vehicle_id": trip["vehicle_id"],
                                    "minutes": minutes,
                                    "arrival_time": arrival_time,
                                    "delay_seconds": stop_update.get("arrival_delay_seconds", 0),
                                }
                            )

        # Sort by arrival time
        predictions.sort(key=lambda x: x["arrival_time"])

        logger.info(f"Found {len(predictions)} predictions for ART stop {stop_id}")
        return predictions
