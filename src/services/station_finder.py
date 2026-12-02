"""Service for finding nearby metro stations and calculating access options."""

import logging
import math

from src.services.line_network import get_network
from src.services.mapping import MappingClient, TravelMode
from src.services.wmata import WMATAClient

logger = logging.getLogger(__name__)


class StationFinder:
    """Find nearby metro stations and calculate how to access them."""

    def __init__(
        self,
        wmata_client: WMATAClient | None = None,
        mapping_client: MappingClient | None = None,
    ):
        """Initialize station finder.

        Args:
            wmata_client: WMATA API client
            mapping_client: Mapping API client for calculating distances
        """
        self.wmata = wmata_client or WMATAClient()
        self.mapping = mapping_client or MappingClient()

    async def find_nearby_stations(
        self,
        coords: tuple[float, float],
        max_distance_miles: float = 1.5,
        max_results: int = 5,
    ) -> list[dict]:
        """Find metro stations within a certain distance.

        Args:
            coords: (latitude, longitude) tuple
            max_distance_miles: Maximum distance to search
            max_results: Maximum number of stations to return

        Returns:
            List of nearby stations with distance and access information
        """
        logger.info(f"Finding stations near {coords} within {max_distance_miles} miles")

        # Get all metro stations
        stations_data = await self.wmata.get_all_stations()
        all_stations = stations_data.get("Stations", [])

        if not all_stations:
            logger.warning("No stations found from WMATA API")
            return []

        # Calculate distance to each station
        stations_with_distance = []
        for station in all_stations:
            station_lat = station.get("Lat")
            station_lon = station.get("Lon")

            if not station_lat or not station_lon:
                continue

            # Calculate straight-line distance
            distance = self._calculate_distance(coords[0], coords[1], station_lat, station_lon)

            if distance <= max_distance_miles:
                stations_with_distance.append(
                    {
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
                        "distance_miles": round(distance, 2),
                    }
                )

        # Sort by distance
        stations_with_distance.sort(key=lambda s: s["distance_miles"])

        # Get top N stations
        nearby_stations = stations_with_distance[:max_results]

        logger.info(f"Found {len(nearby_stations)} stations within {max_distance_miles} miles")

        # Calculate access options for each station
        for station in nearby_stations:
            access = await self.calculate_station_access(
                origin_coords=coords,
                station=station,
            )
            station["access"] = access

        return nearby_stations

    async def calculate_station_access(
        self,
        origin_coords: tuple[float, float],
        station: dict,
    ) -> dict:
        """Calculate how to get to a station (walk, bike, bus).

        Args:
            origin_coords: Origin (lat, lon)
            station: Station dictionary with coordinates

        Returns:
            Dict with access options (walk time, bike time, bus options)
        """
        station_coords = (station["lat"], station["lon"])

        access_options = {}

        # Calculate walking time
        try:
            walk_route = await self.mapping.get_directions(
                origin=origin_coords,
                destination=station_coords,
                mode=TravelMode.WALKING,
            )
            access_options["walk"] = {
                "duration_minutes": round(walk_route["duration_minutes"], 1),
                "distance_miles": round(walk_route["distance_miles"], 2),
                "viable": walk_route["duration_minutes"] <= 20,  # Walking >20 min not ideal
            }
        except Exception as e:
            logger.warning(f"Could not calculate walk time to {station['name']}: {e}")
            access_options["walk"] = {"viable": False}

        # Calculate biking time
        try:
            bike_route = await self.mapping.get_directions(
                origin=origin_coords,
                destination=station_coords,
                mode=TravelMode.BICYCLING,
            )
            access_options["bike"] = {
                "duration_minutes": round(bike_route["duration_minutes"], 1),
                "distance_miles": round(bike_route["distance_miles"], 2),
                "viable": bike_route["duration_minutes"] <= 15,  # Biking >15 min less ideal
            }
        except Exception as e:
            logger.warning(f"Could not calculate bike time to {station['name']}: {e}")
            access_options["bike"] = {"viable": False}

        # Check for bus connections to this station
        try:
            from src.services.wmata import wmata_client

            bus_stops_data = await wmata_client.get_bus_stops()
            bus_stops = bus_stops_data.get("Stops", [])
            station_lat = station.get("lat") or station.get("Lat", 0)
            station_lon = station.get("lon") or station.get("Lon", 0)
            # Find bus stops within 0.25 miles of station
            nearby_routes: list[str] = []
            for stop in bus_stops:
                stop_lat = stop.get("Lat", 0)
                stop_lon = stop.get("Lon", 0)
                if stop_lat and stop_lon and station_lat and station_lon:
                    dlat = abs(stop_lat - station_lat) * 69
                    dlon = abs(stop_lon - station_lon) * 54
                    dist = (dlat**2 + dlon**2) ** 0.5
                    if dist < 0.25:
                        for r in stop.get("Routes", []):
                            if r not in nearby_routes:
                                nearby_routes.append(r)
            access_options["bus"] = {
                "viable": len(nearby_routes) > 0,
                "routes": nearby_routes[:5],
            }
        except Exception as e:
            logger.warning(f"Bus stop lookup unavailable: {e}")
            access_options["bus"] = {"viable": False, "routes": []}

        # Determine best access method
        best_method = None
        best_time = float("inf")

        if access_options["walk"]["viable"]:
            walk_time = access_options["walk"]["duration_minutes"]
            if walk_time < best_time:
                best_time = walk_time
                best_method = "walk"

        if access_options["bike"]["viable"]:
            bike_time = access_options["bike"]["duration_minutes"]
            if bike_time < best_time:
                best_time = bike_time
                best_method = "bike"

        access_options["recommended"] = best_method
        access_options["recommended_time"] = best_time if best_method else None

        return access_options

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

    async def get_station_predictions(self, station_code: str) -> dict:
        """Get real-time train predictions for a station.

        Args:
            station_code: WMATA station code

        Returns:
            Dict with train predictions organized by line
        """
        try:
            predictions_data = await self.wmata.get_rail_predictions(station_code)
            trains = predictions_data.get("Trains", [])

            # Organize by line
            by_line = {}
            for train in trains:
                line = train.get("Line")
                if not line:
                    continue

                if line not in by_line:
                    by_line[line] = []

                by_line[line].append(
                    {
                        "destination": train.get("DestinationName"),
                        "minutes": train.get("Min"),
                        "cars": train.get("Car"),
                    }
                )

            return {
                "station_code": station_code,
                "predictions_by_line": by_line,
                "total_trains": len(trains),
            }

        except Exception as e:
            logger.error(f"Error getting predictions for {station_code}: {e}")
            return {
                "station_code": station_code,
                "predictions_by_line": {},
                "total_trains": 0,
                "error": str(e),
            }

    async def filter_by_lines(
        self,
        stations: list[dict],
        line_codes: list[str],
    ) -> list[dict]:
        """Filter stations to only those serving specific lines.

        Args:
            stations: List of station dictionaries
            line_codes: List of line codes to filter by (e.g., ['BL', 'YL'])

        Returns:
            Filtered list of stations
        """
        filtered = []
        for station in stations:
            station_lines = station.get("line_codes", [])
            # Check if any requested line is served by this station
            if any(line in station_lines for line in line_codes if line):
                filtered.append(station)

        return filtered

    async def calculate_complete_route(
        self,
        origin_coords: tuple[float, float],
        destination_coords: tuple[float, float],
        origin_stations: list[dict],
    ) -> list[dict]:
        """Calculate complete door-to-door metro routes.

        Uses WMATA's station-to-station API for accurate metro travel times,
        and Mapbox for access/egress walking/biking.

        Args:
            origin_coords: (lat, lon) of starting location
            destination_coords: (lat, lon) of ending location
            origin_stations: List of stations near origin (from find_nearby_stations)

        Returns:
            List of complete route dictionaries with metro travel information
        """
        # Find stations near destination
        dest_stations = await self.find_nearby_stations(
            coords=destination_coords,
            max_distance_miles=2.0,  # Slightly larger radius for destination
            max_results=3,
        )

        if not dest_stations:
            logger.warning("No stations found near destination")
            return []

        complete_routes = []

        for origin_station in origin_stations:
            logger.info(f"Finding routes from {origin_station['code']} ({origin_station['name']})")

            # For each origin station, find best route to destination
            best_route = None
            best_time = float("inf")

            for dest_station in dest_stations:
                try:
                    # Get station-to-station travel time from WMATA
                    station_info = await self.wmata.get_station_to_station_info(
                        origin_station["code"],
                        dest_station["code"],
                    )

                    infos = station_info.get("StationToStationInfos", [])
                    if not infos:
                        logger.warning(
                            f"No route info from {origin_station['code']} to {dest_station['code']}"
                        )
                        continue

                    info = infos[0]
                    metro_time = info.get("RailTime", 0)  # In minutes
                    distance_miles = info.get("CompositeMiles", 0)
                    fare = info.get("RailFare", {})

                    # Which lines to ride: validated against WMATA's station/line data
                    origin_lines = {line for line in origin_station.get("line_codes", []) if line}
                    dest_lines = {line for line in dest_station.get("line_codes", []) if line}
                    plan = get_network().best_route(origin_station["name"], dest_station["name"])
                    if plan:
                        lines_plan = plan["lines"]
                        transfer_station = plan["transfer_station"]
                        primary_line = lines_plan[0]
                        requires_transfer = len(lines_plan) > 1
                    else:
                        # Unrecognised station name or no one-transfer route: legacy heuristic
                        lines_plan = []
                        transfer_station = None
                        if origin_lines & dest_lines:
                            primary_line = next(iter(origin_lines & dest_lines))
                            requires_transfer = False
                        else:
                            primary_line = self._find_best_origin_line(origin_lines, dest_lines)
                            requires_transfer = True

                    logger.info(
                        f"Route {origin_station['code']} -> {dest_station['code']}: "
                        f"{metro_time}min, {distance_miles}mi, ${fare.get('PeakTime', 0):.2f} peak fare, "
                        f"line {primary_line}, transfer: {requires_transfer}"
                    )

                    # Calculate egress time (from destination station to final destination)
                    egress = await self.calculate_station_access(
                        origin_coords=destination_coords,
                        station={
                            "code": dest_station["code"],
                            "name": dest_station["name"],
                            "lat": dest_station["lat"],
                            "lon": dest_station["lon"],
                        },
                    )

                    egress_time = egress.get("recommended_time") or 10

                    # Get access time from origin to origin station (already calculated)
                    access = origin_station.get("access", {})
                    access_time = access.get("recommended_time") or 10

                    # Total door-to-door time (access + metro + egress)
                    total_time = access_time + metro_time + egress_time

                    logger.info(
                        f"Complete route: {access_time}min access + {metro_time}min metro + "
                        f"{egress_time}min egress = {total_time}min total"
                    )

                    if total_time < best_time:
                        best_time = total_time
                        best_route = {
                            "dest_station": dest_station,
                            "metro_time": metro_time,
                            "metro_distance_miles": distance_miles,
                            "fare_peak": fare.get("PeakTime", 0),
                            "fare_offpeak": fare.get("OffPeakTime", 0),
                            "egress": egress,
                            "egress_time": round(egress_time, 1),
                            "access_time": round(access_time, 1),
                            "total_dest_time": round(total_time, 1),
                            "primary_line": primary_line,
                            "lines": lines_plan,
                            "transfer_station": transfer_station,
                            "requires_transfer": requires_transfer,
                            "origin_lines": list(origin_lines),
                            "dest_lines": list(dest_lines),
                        }

                except Exception as e:
                    logger.warning(
                        f"Error calculating route from {origin_station['code']} to {dest_station['code']}: {e}"
                    )
                    continue

            if best_route:
                # Add the best route for this origin station
                complete_routes.append(
                    {
                        **origin_station,
                        "route": best_route,
                    }
                )

        logger.info(f"Calculated {len(complete_routes)} complete routes")
        return complete_routes

    def _find_best_origin_line(self, origin_lines: set, dest_lines: set) -> str:
        """Determine which line to take from origin station when transfer is needed.

        DC Metro line connections:
        - Blue (BL) / Orange (OR) / Silver (SV) share core tracks
        - Red (RD) connects at Metro Center, Gallery Place, Fort Totten
        - Yellow (YL) / Green (GR) reach Silver only via a transfer (e.g. L'Enfant Plaza)

        Args:
            origin_lines: Set of lines available at origin station
            dest_lines: Set of lines available at destination station

        Returns:
            Best line code to board at origin
        """
        # If destination is on Silver Line
        if "SV" in dest_lines:
            # Blue Line transfers to Silver at Rosslyn, Metro Center, L'Enfant Plaza
            if "BL" in origin_lines:
                return "BL"
            # Orange Line also connects to Silver
            if "OR" in origin_lines:
                return "OR"

        # If destination is on Blue Line
        if "BL" in dest_lines:
            if "BL" in origin_lines:
                return "BL"
            if "OR" in origin_lines:
                return "OR"
            if "SV" in origin_lines:
                return "SV"

        # Default: return first available line (shouldn't happen if routing is correct)
        return next(iter(origin_lines)) if origin_lines else "Unknown"

    def _count_transfers(self, path: list[dict]) -> int:
        """Count number of transfers in a metro path.

        Args:
            path: List of station dictionaries from WMATA path API

        Returns:
            Number of transfers required
        """
        if len(path) <= 1:
            return 0

        # Count line changes
        transfers = 0
        current_line = None

        for station in path:
            line_code = station.get("LineCode")
            if current_line and line_code and line_code != current_line:
                transfers += 1
            if line_code:
                current_line = line_code

        return transfers
