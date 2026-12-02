"""Service for finding nearby bus stops and calculating bus+metro routes."""

import logging
import math

from src.services.art import ARTClient
from src.services.art_gtfs import get_art_gtfs_data
from src.services.mapping import MappingClient, TravelMode
from src.services.wmata import WMATAClient

logger = logging.getLogger(__name__)


class BusRouteFinder:
    """Find nearby bus stops and calculate multi-modal routes with buses."""

    def __init__(
        self,
        wmata_client: WMATAClient | None = None,
        art_client: ARTClient | None = None,
        mapping_client: MappingClient | None = None,
    ):
        """Initialize bus route finder.

        Args:
            wmata_client: WMATA API client
            art_client: ART (Arlington Transit) API client
            mapping_client: Mapping API client for calculating distances
        """
        self.wmata = wmata_client or WMATAClient()
        self.art = art_client or ARTClient()
        self.mapping = mapping_client or MappingClient()

    async def find_nearby_bus_stops(
        self,
        coords: tuple[float, float],
        route_id: str | None = None,
        max_distance_miles: float = 0.5,
        max_results: int = 10,
        include_art: bool = True,
    ) -> list[dict]:
        """Find bus stops within walking distance from WMATA and ART.

        Args:
            coords: (latitude, longitude) tuple
            route_id: Optional route ID to filter by specific bus route (WMATA only)
            max_distance_miles: Maximum walking distance to bus stop
            max_results: Maximum number of stops to return
            include_art: Include ART (Arlington Transit) stops

        Returns:
            List of nearby bus stops with distance and access information
        """
        logger.info(
            f"Finding bus stops near {coords} within {max_distance_miles} miles"
            f"{' for route ' + route_id if route_id else ''}"
        )

        stops_with_distance = []

        # Get WMATA bus stops (optionally filtered by route)
        try:
            stops_data = await self.wmata.get_bus_stops(route_id=route_id)
            wmata_stops = stops_data.get("Stops", [])

            for stop in wmata_stops:
                stop_lat = stop.get("Lat")
                stop_lon = stop.get("Lon")

                if not stop_lat or not stop_lon:
                    continue

                # Calculate straight-line distance
                distance = self._calculate_distance(coords[0], coords[1], stop_lat, stop_lon)

                if distance <= max_distance_miles:
                    stops_with_distance.append(
                        {
                            "stop_id": stop.get("StopID"),
                            "name": stop.get("Name"),
                            "lat": stop_lat,
                            "lon": stop_lon,
                            "routes": stop.get("Routes", []),
                            "distance_miles": round(distance, 2),
                            "provider": "WMATA",
                        }
                    )
        except Exception as e:
            logger.error(f"Error fetching WMATA stops: {e}")

        # Get ART bus stops if enabled
        if include_art:
            try:
                art_gtfs = await get_art_gtfs_data()
                art_stops = art_gtfs.find_stops_near(
                    coords[0], coords[1], radius_miles=max_distance_miles
                )

                for stop in art_stops:
                    stops_with_distance.append(
                        {
                            "stop_id": stop["stop_id"],
                            "name": stop["name"],
                            "lat": stop["lat"],
                            "lon": stop["lon"],
                            "routes": [],  # Will be populated from predictions
                            "distance_miles": stop["distance_miles"],
                            "provider": "ART",
                        }
                    )
            except Exception as e:
                logger.error(f"Error fetching ART stops: {e}")

        if not stops_with_distance:
            logger.warning(f"No bus stops found{' for route ' + route_id if route_id else ''}")
            return []

        # Sort by distance
        stops_with_distance.sort(key=lambda s: s["distance_miles"])

        # Get top N stops
        nearby_stops = stops_with_distance[:max_results]

        logger.info(
            f"Found {len(nearby_stops)} bus stops within {max_distance_miles} miles "
            f"({sum(1 for s in nearby_stops if s['provider'] == 'WMATA')} WMATA, "
            f"{sum(1 for s in nearby_stops if s['provider'] == 'ART')} ART)"
        )

        # Calculate walking time to each stop
        for stop in nearby_stops:
            access = await self.calculate_stop_access(
                origin_coords=coords,
                stop=stop,
            )
            stop["access"] = access

        return nearby_stops

    async def calculate_stop_access(
        self,
        origin_coords: tuple[float, float],
        stop: dict,
    ) -> dict:
        """Calculate walking time to a bus stop.

        Args:
            origin_coords: Origin (lat, lon)
            stop: Bus stop dictionary with coordinates

        Returns:
            Dict with walking access information
        """
        stop_coords = (stop["lat"], stop["lon"])

        # Calculate walking time
        try:
            walk_route = await self.mapping.get_directions(
                origin=origin_coords,
                destination=stop_coords,
                mode=TravelMode.WALKING,
            )
            return {
                "duration_minutes": round(walk_route["duration_minutes"], 1),
                "distance_miles": round(walk_route["distance_miles"], 2),
                "viable": walk_route["duration_minutes"]
                <= 15,  # Walking >15 min to bus stop not ideal
            }
        except Exception as e:
            logger.warning(f"Could not calculate walk time to {stop['name']}: {e}")
            return {"viable": False}

    async def get_bus_predictions(self, stop_id: str, provider: str = "WMATA") -> list[dict]:
        """Get real-time bus predictions for a stop.

        Args:
            stop_id: Bus stop ID
            provider: Bus provider ("WMATA" or "ART")

        Returns:
            List of bus predictions with route, destination, and arrival time
        """
        try:
            if provider == "ART":
                # Get ART predictions
                predictions = await self.art.get_predictions_for_stop(stop_id)
                return [
                    {
                        "route_id": p["route_id"],
                        "direction": None,  # ART doesn't provide direction text
                        "destination": None,  # Could be enriched from GTFS
                        "minutes": p["minutes"],
                        "vehicle_id": p.get("vehicle_id"),
                        "provider": "ART",
                    }
                    for p in predictions
                ]
            # Get WMATA predictions
            predictions_data = await self.wmata.get_bus_predictions(stop_id)
            predictions = predictions_data.get("Predictions", [])

            return [
                {
                    "route_id": p.get("RouteID"),
                    "direction": p.get("DirectionText"),
                    "destination": p.get("TripHeadSign"),
                    "minutes": p.get("Minutes"),
                    "vehicle_id": p.get("VehicleID"),
                    "provider": "WMATA",
                }
                for p in predictions
            ]

        except Exception as e:
            logger.error(f"Error getting {provider} bus predictions for {stop_id}: {e}")
            return []

    async def find_bus_to_metro_routes(
        self,
        origin_coords: tuple[float, float],
        destination_coords: tuple[float, float] | None = None,
        target_metro_lines: list[str] | None = None,
        max_bus_stops: int = 5,
        max_transfer_stations: int = 3,
    ) -> list[dict]:
        """Find bus routes that connect to metro stations.

        This is useful for finding bus+metro combinations, e.g., taking a bus
        to the Silver Line instead of walking to the Blue Line.

        Args:
            origin_coords: Starting location (lat, lon)
            destination_coords: Optional destination location (lat, lon) for filtering transfers
            target_metro_lines: Optional list of metro lines to prioritize (e.g., ['SV'])
            max_bus_stops: Maximum number of nearby bus stops to consider
            max_transfer_stations: Maximum metro stations to check per bus stop

        Returns:
            List of bus+metro transfer options with timing and routing info
        """
        logger.info(
            f"Finding bus-to-metro connections from {origin_coords}"
            f"{' for lines ' + str(target_metro_lines) if target_metro_lines else ''}"
        )

        # Find nearby bus stops
        nearby_stops = await self.find_nearby_bus_stops(
            coords=origin_coords,
            max_distance_miles=0.5,  # 0.5 mile walk to bus stop
            max_results=max_bus_stops,
        )

        if not nearby_stops:
            logger.warning("No nearby bus stops found")
            return []

        # Get all metro stations
        stations_data = await self.wmata.get_all_stations()
        all_stations = stations_data.get("Stations", [])

        # Filter to target lines if specified
        if target_metro_lines:
            all_stations = [
                s
                for s in all_stations
                if any(s.get(f"LineCode{i}") in target_metro_lines for i in [1, 2, 3, 4])
            ]

        bus_metro_options = []

        for bus_stop in nearby_stops:
            # Get real-time bus predictions
            provider = bus_stop.get("provider", "WMATA")
            predictions = await self.get_bus_predictions(bus_stop["stop_id"], provider=provider)

            if not predictions:
                continue

            # Get unique route IDs from predictions (works for both WMATA and ART)
            route_ids = list({p["route_id"] for p in predictions if p.get("route_id")})

            if not route_ids:
                logger.debug(f"No routes found in predictions for stop {bus_stop['stop_id']}")
                continue

            logger.info(
                f"Found {len(route_ids)} routes at {provider} stop {bus_stop['name']}: {route_ids}"
            )

            # Find metro stations near stops along each route
            for route_id in route_ids:
                # Get stops along this bus route (provider-specific)
                if provider == "ART":
                    # Use GTFS data for ART routes
                    art_gtfs = await get_art_gtfs_data()
                    art_route_stops = art_gtfs.get_stops_for_route(route_id)
                    # Convert to WMATA-like format
                    route_stops = [
                        {
                            "Lat": stop["lat"],
                            "Lon": stop["lon"],
                            "StopID": stop["stop_id"],
                            "Name": stop["name"],
                        }
                        for stop in art_route_stops
                    ]
                else:
                    # WMATA routes
                    route_stops_data = await self.wmata.get_bus_stops(route_id=route_id)
                    route_stops = route_stops_data.get("Stops", [])

                # Find which of these stops are near metro stations
                for route_stop in route_stops:
                    stop_lat = route_stop.get("Lat")
                    stop_lon = route_stop.get("Lon")

                    if not stop_lat or not stop_lon:
                        continue

                    # Check if any metro station is within 0.25 miles of this bus stop
                    nearby_stations = []
                    for station in all_stations:
                        station_lat = station.get("Lat")
                        station_lon = station.get("Lon")

                        if not station_lat or not station_lon:
                            continue

                        distance = self._calculate_distance(
                            stop_lat, stop_lon, station_lat, station_lon
                        )

                        if distance <= 0.25:  # 0.25 mile transfer distance
                            station_info = {
                                "code": station.get("Code"),
                                "name": station.get("Name"),
                                "lat": station_lat,
                                "lon": station_lon,
                                "line_codes": [
                                    station.get("LineCode1"),
                                    station.get("LineCode2"),
                                    station.get("LineCode3"),
                                    station.get("LineCode4"),
                                ],
                                "distance_from_bus_stop_miles": round(distance, 2),
                            }

                            # If destination provided, check if station is toward destination
                            if destination_coords:
                                if self._is_station_toward_destination(
                                    origin_coords, (station_lat, station_lon), destination_coords
                                ):
                                    nearby_stations.append(station_info)
                            else:
                                # No destination filtering
                                nearby_stations.append(station_info)

                    # If we found metro stations near this bus stop, create a transfer option
                    for station in nearby_stations[:max_transfer_stations]:
                        # Find soonest bus arrival
                        route_predictions = [p for p in predictions if p["route_id"] == route_id]

                        if not route_predictions:
                            continue

                        # Get next bus
                        next_bus = route_predictions[0]
                        minutes_value = next_bus["minutes"]
                        # Handle both string and int types from WMATA API
                        if isinstance(minutes_value, str):
                            bus_wait_time = int(minutes_value) if minutes_value.isdigit() else 5
                        else:
                            bus_wait_time = int(minutes_value) if minutes_value else 5

                        # Estimate bus travel time (rough estimate: 2 min per stop)
                        # This is approximate - real bus travel time would need route shape analysis
                        estimated_bus_time = 10  # Conservative estimate

                        # Calculate total access time
                        walk_to_stop = bus_stop["access"]["duration_minutes"]
                        transfer_walk = (
                            station["distance_from_bus_stop_miles"] * 20
                        )  # ~20 min/mile walk

                        total_access_time = (
                            walk_to_stop + bus_wait_time + estimated_bus_time + transfer_walk
                        )

                        bus_metro_options.append(
                            {
                                "type": "bus_to_metro",
                                "bus_stop": {
                                    "stop_id": bus_stop["stop_id"],
                                    "name": bus_stop["name"],
                                    "walk_time_minutes": walk_to_stop,
                                },
                                "bus_route": {
                                    "route_id": route_id,
                                    "next_arrival_minutes": bus_wait_time,
                                    "estimated_ride_time_minutes": estimated_bus_time,
                                    "destination": next_bus["destination"],
                                },
                                "metro_station": station,
                                "transfer_walk_minutes": round(transfer_walk, 1),
                                "total_access_time_minutes": round(total_access_time, 1),
                                "viable": total_access_time <= 45,  # Max 45 min total access time
                            }
                        )

        # Sort by total access time
        bus_metro_options.sort(key=lambda x: x["total_access_time_minutes"])

        logger.info(f"Found {len(bus_metro_options)} bus-to-metro transfer options")

        return bus_metro_options

    async def find_direct_bus_routes(
        self,
        origin_coords: tuple[float, float],
        destination_coords: tuple[float, float],
        max_origin_stops: int = 5,
        max_dest_stops: int = 5,
    ) -> list[dict]:
        """Find direct bus routes from origin to destination.

        Args:
            origin_coords: Starting location (lat, lon)
            destination_coords: Ending location (lat, lon)
            max_origin_stops: Max bus stops to check near origin
            max_dest_stops: Max bus stops to check near destination

        Returns:
            List of direct bus route options
        """
        logger.info(f"Finding direct bus routes from {origin_coords} to {destination_coords}")

        # Find stops near origin and destination
        origin_stops = await self.find_nearby_bus_stops(
            coords=origin_coords,
            max_distance_miles=0.5,
            max_results=max_origin_stops,
        )

        dest_stops = await self.find_nearby_bus_stops(
            coords=destination_coords,
            max_distance_miles=0.5,
            max_results=max_dest_stops,
        )

        if not origin_stops or not dest_stops:
            logger.warning("No bus stops found near origin or destination")
            return []

        direct_routes = []

        # Find common routes between origin and destination stops
        for origin_stop in origin_stops:
            origin_routes = {
                r if isinstance(r, str) else r.get("RouteID") for r in origin_stop.get("routes", [])
            }

            for dest_stop in dest_stops:
                dest_routes = {
                    r if isinstance(r, str) else r.get("RouteID")
                    for r in dest_stop.get("routes", [])
                }

                # Find shared routes (direct connection)
                shared_routes = origin_routes & dest_routes

                for route_id in shared_routes:
                    # Get predictions for this route at origin stop
                    provider = origin_stop.get("provider", "WMATA")
                    predictions = await self.get_bus_predictions(
                        origin_stop["stop_id"], provider=provider
                    )
                    route_predictions = [p for p in predictions if p["route_id"] == route_id]

                    if not route_predictions:
                        continue

                    next_bus = route_predictions[0]
                    minutes_value = next_bus["minutes"]
                    # Handle both string and int types from WMATA API
                    if isinstance(minutes_value, str):
                        bus_wait_time = int(minutes_value) if minutes_value.isdigit() else 5
                    else:
                        bus_wait_time = int(minutes_value) if minutes_value else 5

                    # Estimate bus travel time (rough)
                    estimated_bus_time = 15  # Conservative estimate

                    total_time = (
                        origin_stop["access"]["duration_minutes"]
                        + bus_wait_time
                        + estimated_bus_time
                        + dest_stop["access"]["duration_minutes"]
                    )

                    direct_routes.append(
                        {
                            "type": "direct_bus",
                            "route_id": route_id,
                            "origin_stop": {
                                "stop_id": origin_stop["stop_id"],
                                "name": origin_stop["name"],
                                "walk_time_minutes": origin_stop["access"]["duration_minutes"],
                            },
                            "dest_stop": {
                                "stop_id": dest_stop["stop_id"],
                                "name": dest_stop["name"],
                                "walk_time_minutes": dest_stop["access"]["duration_minutes"],
                            },
                            "next_bus_minutes": bus_wait_time,
                            "estimated_bus_time_minutes": estimated_bus_time,
                            "total_time_minutes": round(total_time, 1),
                            "destination": next_bus["destination"],
                        }
                    )

        # Sort by total time
        direct_routes.sort(key=lambda x: x["total_time_minutes"])

        logger.info(f"Found {len(direct_routes)} direct bus route options")

        return direct_routes

    def _calculate_distance(
        self,
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float,
    ) -> float:
        """Calculate straight-line distance between two coordinates.

        Uses Haversine formula for distance on a sphere.

        Args:
            lat1: Origin latitude
            lon1: Origin longitude
            lat2: Destination latitude
            lon2: Destination longitude

        Returns:
            Distance in miles
        """
        # Convert to radians
        lat1_rad = math.radians(lat1)
        lat2_rad = math.radians(lat2)
        delta_lat = math.radians(lat2 - lat1)
        delta_lon = math.radians(lon2 - lon1)

        # Haversine formula
        a = (
            math.sin(delta_lat / 2) ** 2
            + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(delta_lon / 2) ** 2
        )
        c = 2 * math.asin(math.sqrt(a))

        # Earth's radius in miles
        radius_miles = 3956

        return radius_miles * c

    def _is_station_toward_destination(
        self,
        origin_coords: tuple[float, float],
        station_coords: tuple[float, float],
        destination_coords: tuple[float, float],
    ) -> bool:
        """Check if a transfer station is in the direction toward the destination.

        This prevents suggesting transfers that go backward or sideways from the destination.

        Args:
            origin_coords: Starting location (lat, lon)
            station_coords: Transfer station location (lat, lon)
            destination_coords: Final destination (lat, lon)

        Returns:
            True if the station reduces distance to destination, False otherwise
        """
        # Calculate distances
        origin_to_dest = self._calculate_distance(
            origin_coords[0], origin_coords[1], destination_coords[0], destination_coords[1]
        )
        station_to_dest = self._calculate_distance(
            station_coords[0], station_coords[1], destination_coords[0], destination_coords[1]
        )

        # Station should be closer to destination than origin
        # Add small tolerance (0.5 miles) for stations that are slightly off the direct path
        # but still useful (e.g., going slightly out of the way to get to a better line)
        return station_to_dest < (origin_to_dest + 0.5)
