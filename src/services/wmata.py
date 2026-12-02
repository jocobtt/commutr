"""WMATA API client for metro and bus data."""

import logging
import time
from typing import Any

import httpx

from src.config import settings
from src.utils.circuit_breaker import circuit_breaker

logger = logging.getLogger(__name__)


class WMATAClient:
    """Client for interacting with WMATA APIs."""

    BASE_URL = "https://api.wmata.com"

    # Class-level cache for station data (shared across instances)
    _stations_cache = None
    _stations_cache_time = 0
    _CACHE_TTL = 3600  # 1 hour - station list doesn't change often

    def __init__(self, api_key: str | None = None):
        """Initialize WMATA client.

        Args:
            api_key: WMATA API key. If not provided, uses settings.wmata_api_key
        """
        self.api_key = api_key or settings.wmata_api_key
        if not self.api_key:
            logger.warning("WMATA API key not configured")

        self.client = httpx.AsyncClient(
            base_url=self.BASE_URL,
            headers={
                "api_key": self.api_key,
                "Accept": "application/json",
            },
            timeout=30.0,
        )

    async def close(self):
        """Close the HTTP client."""
        await self.client.aclose()

    @circuit_breaker(
        name="wmata_api",
        failure_threshold=3,
        timeout=300.0,  # 5 minutes
    )
    async def _request(self, endpoint: str, params: dict[str, Any] | None = None) -> dict:
        """Make a request to the WMATA API with circuit breaker protection.

        If WMATA API fails 3 times, the circuit opens and blocks requests
        for 5 minutes to allow the service to recover.

        Args:
            endpoint: API endpoint path
            params: Optional query parameters

        Returns:
            JSON response as dictionary

        Raises:
            httpx.HTTPError: If request fails
            CircuitBreakerError: If circuit breaker is open
        """
        try:
            response = await self.client.get(endpoint, params=params)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as e:
            logger.error(f"WMATA API request failed: {e}")
            raise

    # === Metro Rail Methods ===

    async def get_rail_predictions(self, station_code: str) -> dict:
        """Get real-time train predictions for a station.

        Args:
            station_code: WMATA station code (e.g., 'A01' for Metro Center)

        Returns:
            Dictionary with train predictions
        """
        logger.info(f"Fetching rail predictions for station {station_code}")
        return await self._request(
            "/StationPrediction.svc/json/GetPrediction/{StationCode}",
            params={"StationCode": station_code},
        )

    async def get_all_stations(self) -> dict:
        """Get information about all metro stations.

        Uses a 1-hour cache to reduce API calls since station data rarely changes.

        Returns:
            Dictionary with all station information
        """
        # Check if cache is valid
        current_time = time.time()
        if (
            WMATAClient._stations_cache is not None
            and (current_time - WMATAClient._stations_cache_time) < WMATAClient._CACHE_TTL
        ):
            logger.debug("Using cached station data")
            return WMATAClient._stations_cache

        # Cache miss or expired - fetch fresh data
        logger.info("Fetching all metro stations from API")
        stations = await self._request("/Rail.svc/json/jStations")

        # Update cache
        WMATAClient._stations_cache = stations
        WMATAClient._stations_cache_time = current_time

        return stations

    async def get_lines(self) -> dict:
        """Get information about all metro lines.

        Returns:
            Dictionary with all line information
        """
        logger.info("Fetching all metro lines")
        return await self._request("/Rail.svc/json/jLines")

    async def get_rail_incidents(self) -> dict:
        """Get current incidents affecting metro rail service.

        Returns:
            Dictionary with current incidents
        """
        logger.info("Fetching rail incidents")
        return await self._request("/Incidents.svc/json/Incidents")

    async def get_station_to_station_info(
        self,
        from_station_code: str,
        to_station_code: str,
    ) -> dict:
        """Get travel time and fare information between two stations.

        This is more reliable than jPath which often returns empty results.

        Args:
            from_station_code: Origin station code (e.g., "C08" for Pentagon City)
            to_station_code: Destination station code (e.g., "N06" for Wiehle-Reston East)

        Returns:
            Dictionary with station-to-station information including:
            - RailTime: Travel time in minutes
            - CompositeMiles: Distance in miles
            - RailFare: Fare information (peak, off-peak, senior/disabled)
        """
        logger.info(
            f"Fetching station-to-station info from {from_station_code} to {to_station_code}"
        )
        return await self._request(
            "/Rail.svc/json/jSrcStationToDstStationInfo",
            params={
                "FromStationCode": from_station_code,
                "ToStationCode": to_station_code,
            },
        )

    # === Bus Methods ===

    async def get_bus_predictions(self, stop_id: str) -> dict:
        """Get real-time bus arrival predictions for a stop.

        Args:
            stop_id: WMATA bus stop ID

        Returns:
            Dictionary with bus predictions
        """
        logger.info(f"Fetching bus predictions for stop {stop_id}")
        return await self._request(
            "/NextBusService.svc/json/jPredictions",
            params={"StopID": stop_id},
        )

    async def get_bus_routes(self) -> dict:
        """Get information about all bus routes.

        Returns:
            Dictionary with all bus route information
        """
        logger.info("Fetching all bus routes")
        return await self._request("/Bus.svc/json/jRoutes")

    async def get_bus_stops(self, route_id: str | None = None) -> dict:
        """Get bus stops, optionally filtered by route.

        Args:
            route_id: Optional route ID to filter stops

        Returns:
            Dictionary with bus stop information
        """
        logger.info(f"Fetching bus stops for route {route_id if route_id else 'all'}")
        params = {"RouteID": route_id} if route_id else None
        return await self._request("/Bus.svc/json/jStops", params=params)

    async def get_bus_incidents(self) -> dict:
        """Get current incidents affecting bus service.

        Returns:
            Dictionary with current bus incidents
        """
        logger.info("Fetching bus incidents")
        return await self._request("/Incidents.svc/json/BusIncidents")

    # === Convenience Methods ===

    async def get_all_incidents(self) -> dict:
        """Get all current incidents (both rail and bus).

        Returns:
            Dictionary with all incidents combined
        """
        logger.info("Fetching all incidents")
        rail_incidents = await self.get_rail_incidents()
        bus_incidents = await self.get_bus_incidents()

        return {
            "rail_incidents": rail_incidents.get("Incidents", []),
            "bus_incidents": bus_incidents.get("BusIncidents", []),
        }

    async def health_check(self) -> bool:
        """Check if WMATA API is accessible.

        Returns:
            True if API is accessible, False otherwise
        """
        try:
            await self.get_lines()
            return True
        except Exception as e:
            logger.error(f"WMATA API health check failed: {e}")
            return False

    # === Enhanced Methods for Route Planning ===

    async def get_station_by_name(self, name: str) -> dict | None:
        """Find a station by name (case-insensitive partial match).

        Args:
            name: Station name or partial name

        Returns:
            Station info if found, None otherwise
        """
        stations_data = await self.get_all_stations()
        stations = stations_data.get("Stations", [])

        name_lower = name.lower()
        for station in stations:
            if name_lower in station.get("Name", "").lower():
                return station

        return None

    async def get_next_trains_for_line(
        self, station_code: str, line_code: str, limit: int = 5
    ) -> list[dict]:
        """Get next trains for a specific line at a station.

        Args:
            station_code: WMATA station code
            line_code: Line code (e.g., 'SV' for Silver)
            limit: Maximum number of trains to return

        Returns:
            List of upcoming trains on that line
        """
        predictions = await self.get_rail_predictions(station_code)
        trains = predictions.get("Trains", [])

        # Filter by line
        line_trains = [train for train in trains if train.get("Line") == line_code]

        return line_trains[:limit]

    async def check_line_status(self, line_code: str) -> dict:
        """Check if a specific Metro line has any delays or incidents.

        Args:
            line_code: Line code (e.g., 'SV' for Silver, 'BL' for Blue)

        Returns:
            Dict with status information
        """
        incidents_data = await self.get_rail_incidents()
        incidents = incidents_data.get("Incidents", [])

        # Filter incidents affecting this line
        line_incidents = []
        for incident in incidents:
            lines_affected = incident.get("LinesAffected", "")
            if line_code in lines_affected:
                line_incidents.append(
                    {
                        "description": incident.get("Description"),
                        "date_updated": incident.get("DateUpdated"),
                        "incident_type": incident.get("IncidentType"),
                    }
                )

        return {
            "line": line_code,
            "status": "delays" if line_incidents else "normal",
            "incidents": line_incidents,
            "incident_count": len(line_incidents),
        }

    async def get_path_between_stations(self, from_station: str, to_station: str) -> dict:
        """Get the path (route) between two stations.

        Args:
            from_station: Origin station code
            to_station: Destination station code

        Returns:
            Dict with path information
        """
        return await self._request(
            "/Rail.svc/json/jPath",
            params={"FromStationCode": from_station, "ToStationCode": to_station},
        )

    async def get_station_info(self, station_code: str) -> dict:
        """Get detailed information about a specific station.

        Args:
            station_code: WMATA station code (e.g., 'C07')

        Returns:
            Dict with station details including location, lines served, etc.
        """
        logger.info(f"Fetching station info for {station_code}")
        return await self._request(
            "/Rail.svc/json/jStationInfo",
            params={"StationCode": station_code},
        )


# Station codes for South Arlington to Reston commute
STATION_CODES = {
    "pentagon_city": "C07",
    "rosslyn": "C05",
    "wiehle_reston_east": "N06",
    "reston_town_center": "N04",
    "herndon": "N03",
    "dulles_airport": "N02",
    "ashburn": "N01",
}

# Line codes
LINE_CODES = {
    "silver": "SV",
    "blue": "BL",
    "orange": "OR",
    "red": "RD",
    "green": "GR",
    "yellow": "YL",
}


# Helper function to get line name from code
def get_line_name(code: str) -> str:
    """Convert line code to human-readable name."""
    code_to_name = {v: k.title() for k, v in LINE_CODES.items()}
    return code_to_name.get(code, code)


# Global WMATA client instance
wmata_client = WMATAClient()
