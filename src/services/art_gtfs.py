"""Arlington Transit GTFS static data handler."""

import csv
import logging
import zipfile
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)


class ARTGTFSData:
    """Handler for ART GTFS static data (stops, routes, etc.)."""

    GTFS_URL = "https://www.arlingtontransit.com/shared/content/gtfs/art/google_transit.zip"
    CACHE_DIR = Path("data/gtfs/art")

    def __init__(self):
        """Initialize GTFS data handler."""
        self.stops = {}
        self.routes = {}
        self.stop_times = {}
        self.trips = {}
        self._loaded = False

    async def load_data(self, force_refresh: bool = False) -> bool:
        """Load GTFS data from cache or download if needed.

        Args:
            force_refresh: Force re-download even if cached

        Returns:
            True if data loaded successfully
        """
        if self._loaded and not force_refresh:
            return True

        try:
            # Check if cached data exists
            cache_file = self.CACHE_DIR / "google_transit.zip"

            if force_refresh or not cache_file.exists():
                logger.info("Downloading ART GTFS data")
                await self._download_gtfs()

            # Load data from zip
            logger.info("Loading ART GTFS data from cache")
            self._parse_gtfs(cache_file)

            self._loaded = True
            logger.info(f"Loaded ART GTFS data: {len(self.stops)} stops, {len(self.routes)} routes")
            return True

        except Exception as e:
            logger.error(f"Error loading ART GTFS data: {e}")
            return False

    async def _download_gtfs(self):
        """Download GTFS zip file."""
        self.CACHE_DIR.mkdir(parents=True, exist_ok=True)

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(self.GTFS_URL)
            response.raise_for_status()

            cache_file = self.CACHE_DIR / "google_transit.zip"
            cache_file.write_bytes(response.content)
            logger.info(f"Downloaded GTFS data to {cache_file}")

    def _parse_gtfs(self, zip_path: Path):
        """Parse GTFS zip file and extract data.

        Args:
            zip_path: Path to GTFS zip file
        """
        with zipfile.ZipFile(zip_path) as zf:
            # Parse stops.txt
            if "stops.txt" in zf.namelist():
                with zf.open("stops.txt") as f:
                    reader = csv.DictReader(f.read().decode("utf-8-sig").splitlines())
                    for row in reader:
                        self.stops[row["stop_id"]] = {
                            "stop_id": row["stop_id"],
                            "name": row["stop_name"],
                            "lat": float(row["stop_lat"]),
                            "lon": float(row["stop_lon"]),
                            "code": row.get("stop_code", ""),
                            "desc": row.get("stop_desc", ""),
                        }

            # Parse routes.txt
            if "routes.txt" in zf.namelist():
                with zf.open("routes.txt") as f:
                    reader = csv.DictReader(f.read().decode("utf-8-sig").splitlines())
                    for row in reader:
                        self.routes[row["route_id"]] = {
                            "route_id": row["route_id"],
                            "short_name": row.get("route_short_name", ""),
                            "long_name": row.get("route_long_name", ""),
                            "type": row.get("route_type", ""),
                            "color": row.get("route_color", ""),
                        }

            # Parse trips.txt to map routes to stops
            if "trips.txt" in zf.namelist():
                with zf.open("trips.txt") as f:
                    reader = csv.DictReader(f.read().decode("utf-8-sig").splitlines())
                    for row in reader:
                        trip_id = row["trip_id"]
                        route_id = row["route_id"]
                        self.trips[trip_id] = {
                            "trip_id": trip_id,
                            "route_id": route_id,
                            "service_id": row.get("service_id"),
                            "trip_headsign": row.get("trip_headsign", ""),
                            "direction_id": row.get("direction_id", ""),
                        }

            # Parse stop_times.txt to build route-stop mappings
            if "stop_times.txt" in zf.namelist():
                with zf.open("stop_times.txt") as f:
                    reader = csv.DictReader(f.read().decode("utf-8-sig").splitlines())
                    for row in reader:
                        trip_id = row["trip_id"]
                        stop_id = row["stop_id"]

                        if trip_id not in self.stop_times:
                            self.stop_times[trip_id] = []

                        self.stop_times[trip_id].append(
                            {
                                "stop_id": stop_id,
                                "stop_sequence": int(row.get("stop_sequence", 0)),
                                "arrival_time": row.get("arrival_time"),
                                "departure_time": row.get("departure_time"),
                            }
                        )

    def get_stop(self, stop_id: str) -> dict | None:
        """Get stop information by ID.

        Args:
            stop_id: ART stop ID

        Returns:
            Stop information or None if not found
        """
        return self.stops.get(stop_id)

    def get_route(self, route_id: str) -> dict | None:
        """Get route information by ID.

        Args:
            route_id: ART route ID

        Returns:
            Route information or None if not found
        """
        return self.routes.get(route_id)

    def get_all_stops(self) -> list[dict]:
        """Get all stops.

        Returns:
            List of all stop dictionaries
        """
        return list(self.stops.values())

    def get_stops_for_route(self, route_id: str) -> list[dict]:
        """Get all stops served by a specific route.

        Args:
            route_id: ART route ID

        Returns:
            List of stop dictionaries with coordinates
        """
        # Find all trips for this route
        route_trips = [t for t in self.trips.values() if t["route_id"] == route_id]

        if not route_trips:
            return []

        # Get unique stops from all trips on this route
        stop_ids = set()
        for trip in route_trips:
            trip_id = trip["trip_id"]
            if trip_id in self.stop_times:
                for stop_time in self.stop_times[trip_id]:
                    stop_ids.add(stop_time["stop_id"])

        # Return full stop information
        stops = []
        for stop_id in stop_ids:
            if stop_id in self.stops:
                stops.append(self.stops[stop_id])

        return stops

    def find_stops_near(self, lat: float, lon: float, radius_miles: float = 0.5) -> list[dict]:
        """Find stops within radius of coordinates.

        Args:
            lat: Latitude
            lon: Longitude
            radius_miles: Search radius in miles

        Returns:
            List of nearby stops with distance
        """
        import math

        nearby = []

        for stop in self.stops.values():
            # Haversine distance calculation
            lat1_rad = math.radians(lat)
            lat2_rad = math.radians(stop["lat"])
            delta_lat = math.radians(stop["lat"] - lat)
            delta_lon = math.radians(stop["lon"] - lon)

            a = (
                math.sin(delta_lat / 2) ** 2
                + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(delta_lon / 2) ** 2
            )
            c = 2 * math.asin(math.sqrt(a))
            distance_miles = 3956 * c

            if distance_miles <= radius_miles:
                stop_with_distance = stop.copy()
                stop_with_distance["distance_miles"] = round(distance_miles, 2)
                nearby.append(stop_with_distance)

        # Sort by distance
        nearby.sort(key=lambda s: s["distance_miles"])
        return nearby


# Global instance
_art_gtfs_data = None


async def get_art_gtfs_data() -> ARTGTFSData:
    """Get global ART GTFS data instance.

    Returns:
        ARTGTFSData instance with loaded data
    """
    global _art_gtfs_data
    if _art_gtfs_data is None:
        _art_gtfs_data = ARTGTFSData()
        await _art_gtfs_data.load_data()
    return _art_gtfs_data
