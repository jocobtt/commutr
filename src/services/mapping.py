"""Mapping API client for routing and directions."""

import logging
from enum import Enum
from urllib.parse import quote

import httpx

from src.config import settings

logger = logging.getLogger(__name__)


class TravelMode(str, Enum):
    """Travel modes for routing."""

    WALKING = "walking"
    BICYCLING = "bicycling"
    DRIVING = "driving"
    TRANSIT = "transit"


class MappingClient:
    """Client for fetching routing and directions data."""

    def __init__(self, api_key: str | None = None, provider: str | None = None):
        """Initialize mapping client.

        Args:
            api_key: Mapping API key. If not provided, uses settings.maps_api_key
            provider: Mapping provider ('google' or 'mapbox')
        """
        self.api_key = api_key or settings.maps_api_key
        self.provider = provider or settings.maps_provider

        if self.provider == "google":
            self.base_url = "https://maps.googleapis.com/maps/api"
        elif self.provider == "mapbox":
            self.base_url = "https://api.mapbox.com"
        else:
            raise ValueError(f"Unsupported mapping provider: {self.provider}")

        self.client = httpx.AsyncClient(timeout=30.0)

        # Walking speed adjustment for user's custom speed
        # Mapbox default: ~20 min/mile (3 mph)
        # User speed: 14-17 min/mile (~3.5-4.3 mph)
        self.walking_speed_factor = 20.0 / settings.walking_speed_min_per_mile

    async def close(self):
        """Close the HTTP client."""
        await self.client.aclose()

    async def get_directions(
        self,
        origin: str | tuple[float, float],
        destination: str | tuple[float, float],
        mode: TravelMode = TravelMode.WALKING,
        departure_time: str | None = None,
    ) -> dict:
        """Get directions between two points.

        Args:
            origin: Origin address or (lat, lon) tuple
            destination: Destination address or (lat, lon) tuple
            mode: Travel mode
            departure_time: Optional departure time for traffic data

        Returns:
            Dictionary with route information
        """
        logger.info(f"Fetching {mode.value} directions from {origin} to {destination}")

        if self.provider == "google":
            return await self._get_google_directions(origin, destination, mode, departure_time)
        if self.provider == "mapbox":
            return await self._get_mapbox_directions(origin, destination, mode)
        raise ValueError(f"Unsupported provider: {self.provider}")

    async def _get_google_directions(
        self,
        origin: str | tuple[float, float],
        destination: str | tuple[float, float],
        mode: TravelMode,
        departure_time: str | None = None,
    ) -> dict:
        """Get directions from Google Maps API.

        Args:
            origin: Origin address or coordinates
            destination: Destination address or coordinates
            mode: Travel mode
            departure_time: Optional departure time

        Returns:
            Normalized route data
        """
        # Convert coordinates to string format
        origin_str = f"{origin[0]},{origin[1]}" if isinstance(origin, tuple) else origin
        dest_str = (
            f"{destination[0]},{destination[1]}" if isinstance(destination, tuple) else destination
        )

        # Map our TravelMode to Google's mode
        google_mode = mode.value
        if mode == TravelMode.BICYCLING:
            google_mode = "bicycling"

        params = {
            "origin": origin_str,
            "destination": dest_str,
            "mode": google_mode,
            "key": self.api_key,
            "units": "imperial",
        }

        if departure_time:
            params["departure_time"] = departure_time

        try:
            response = await self.client.get(f"{self.base_url}/directions/json", params=params)
            response.raise_for_status()
            data = response.json()

            if data["status"] != "OK":
                logger.error(f"Google Directions API error: {data['status']}")
                raise Exception(f"Google API error: {data.get('status')}")

            route = data["routes"][0]
            leg = route["legs"][0]

            return {
                "distance_miles": leg["distance"]["value"] / 1609.34,  # meters to miles
                "duration_minutes": leg["duration"]["value"] / 60,  # seconds to minutes
                "duration_in_traffic_minutes": (
                    leg.get("duration_in_traffic", {}).get("value", leg["duration"]["value"]) / 60
                    if mode == TravelMode.DRIVING
                    else None
                ),
                "start_address": leg["start_address"],
                "end_address": leg["end_address"],
                "steps": [
                    {
                        "instruction": step["html_instructions"],
                        "distance_miles": step["distance"]["value"] / 1609.34,
                        "duration_minutes": step["duration"]["value"] / 60,
                    }
                    for step in leg["steps"]
                ],
                "polyline": route["overview_polyline"]["points"],
                "raw": data,
            }
        except httpx.HTTPError as e:
            logger.error(f"Google Directions API request failed: {e}")
            raise

    async def _get_mapbox_directions(
        self,
        origin: str | tuple[float, float],
        destination: str | tuple[float, float],
        mode: TravelMode,
    ) -> dict:
        """Get directions from Mapbox API.

        Args:
            origin: Origin coordinates (lat, lon) or address
            destination: Destination coordinates or address
            mode: Travel mode

        Returns:
            Normalized route data with alternatives and traffic info
        """
        # Geocode addresses if needed
        if isinstance(origin, str):
            origin_coords = await self._mapbox_geocode(origin)
            if not origin_coords:
                raise ValueError(f"Could not geocode origin: {origin}")
            origin = origin_coords

        if isinstance(destination, str):
            dest_coords = await self._mapbox_geocode(destination)
            if not dest_coords:
                raise ValueError(f"Could not geocode destination: {destination}")
            destination = dest_coords

        # Mapbox uses lon,lat format (reversed from normal lat,lon)
        origin_str = f"{origin[1]},{origin[0]}"
        dest_str = f"{destination[1]},{destination[0]}"

        # Map our TravelMode to Mapbox profile
        mapbox_profile = {
            TravelMode.WALKING: "walking",
            TravelMode.BICYCLING: "cycling",
            TravelMode.DRIVING: "driving-traffic",
        }.get(mode, "walking")

        params = {
            "access_token": self.api_key,
            "steps": "true",
            "overview": "full",
            "geometries": "polyline",
            "alternatives": "true",  # Get alternative routes
        }

        # Add annotations for driving to get traffic data
        if mode == TravelMode.DRIVING:
            params["annotations"] = "duration,distance,speed,congestion"

        try:
            response = await self.client.get(
                f"{self.base_url}/directions/v5/mapbox/{mapbox_profile}/{origin_str};{dest_str}",
                params=params,
            )
            response.raise_for_status()
            data = response.json()

            if not data.get("routes"):
                raise ValueError("No routes found")

            route = data["routes"][0]
            leg = route["legs"][0]

            # Base duration
            duration_seconds = route["duration"]

            # Apply walking speed adjustment for walking mode
            if mode == TravelMode.WALKING:
                duration_seconds = duration_seconds * self.walking_speed_factor
                walking_adjusted = True
            else:
                walking_adjusted = False

            # Parse traffic congestion for driving
            traffic_info = None
            if mode == TravelMode.DRIVING:
                congestion_levels = leg.get("annotation", {}).get("congestion", [])
                if congestion_levels:
                    traffic_info = self._analyze_congestion(congestion_levels)

            # Parse alternatives
            alternatives = []
            for alt_route in data["routes"][1:]:
                alt_duration = alt_route["duration"]
                if mode == TravelMode.WALKING:
                    alt_duration = alt_duration * self.walking_speed_factor

                alternatives.append(
                    {
                        "distance_miles": alt_route["distance"] / 1609.34,
                        "duration_minutes": alt_duration / 60,
                    }
                )

            return {
                "distance_miles": route["distance"] / 1609.34,  # meters to miles
                "duration_minutes": duration_seconds / 60,  # seconds to minutes
                "duration_in_traffic_minutes": duration_seconds / 60
                if mode == TravelMode.DRIVING
                else None,
                "start_address": None,  # Mapbox doesn't provide addresses
                "end_address": None,
                "steps": [
                    {
                        "instruction": step["maneuver"]["instruction"],
                        "distance_miles": step["distance"] / 1609.34,
                        "duration_minutes": step["duration"] / 60,
                    }
                    for step in leg["steps"]
                ],
                "polyline": route["geometry"],
                "alternatives": alternatives,
                "traffic": traffic_info,
                "walking_speed_adjusted": walking_adjusted,
                "raw": data,
            }
        except httpx.HTTPError as e:
            logger.error(f"Mapbox Directions API request failed: {e}")
            raise

    async def get_matrix(
        self,
        sources: list[tuple[float, float]],
        destinations: list[tuple[float, float]],
        mode: TravelMode = TravelMode.DRIVING,
    ) -> dict:
        """Get distance/duration matrix between multiple points.

        Useful for calculating travel times from multiple origin stations
        to multiple destination stations.

        Args:
            sources: List of (lat, lon) tuples for origins
            destinations: List of (lat, lon) tuples for destinations
            mode: Travel mode

        Returns:
            Matrix of durations and distances between all source-destination pairs
        """
        if self.provider != "mapbox":
            raise ValueError("Matrix API is only supported with Mapbox provider")

        logger.info(
            f"Getting matrix for {len(sources)} sources to {len(destinations)} destinations"
        )

        # Map our TravelMode to Mapbox profile
        mapbox_profile = {
            TravelMode.WALKING: "walking",
            TravelMode.BICYCLING: "cycling",
            TravelMode.DRIVING: "driving-traffic",
        }.get(mode, "driving-traffic")

        # Combine all coordinates (Mapbox uses lon,lat format)
        all_coords = sources + destinations
        coordinates_str = ";".join([f"{lon},{lat}" for lat, lon in all_coords])

        # Build source and destination indices
        source_indices = ";".join([str(i) for i in range(len(sources))])
        dest_indices = ";".join([str(i + len(sources)) for i in range(len(destinations))])

        url = f"{self.base_url}/directions-matrix/v1/mapbox/{mapbox_profile}/{coordinates_str}"

        params = {
            "access_token": self.api_key,
            "sources": source_indices,
            "destinations": dest_indices,
            "annotations": "duration,distance",
        }

        try:
            response = await self.client.get(url, params=params)
            response.raise_for_status()
            data = response.json()

            # Parse matrix results
            durations = data.get("durations", [])
            distances = data.get("distances", [])

            # Apply walking speed adjustment if needed
            if mode == TravelMode.WALKING:
                durations = [
                    [d * self.walking_speed_factor if d is not None else None for d in row]
                    for row in durations
                ]

            return {
                "sources": sources,
                "destinations": destinations,
                "durations_seconds": durations,
                "durations_minutes": [
                    [round(d / 60, 1) if d is not None else None for d in row] for row in durations
                ],
                "distances_meters": distances,
                "distances_miles": [
                    [round(d / 1609.34, 2) if d is not None else None for d in row]
                    for row in distances
                ],
            }

        except httpx.HTTPStatusError as e:
            logger.error(f"Mapbox Matrix API error: {e.response.status_code} - {e.response.text}")
            return {"error": f"API error: {e.response.status_code}"}
        except Exception as e:
            logger.error(f"Error getting matrix: {e}")
            return {"error": str(e)}

    def _analyze_congestion(self, congestion_levels: list[str]) -> dict:
        """Analyze congestion data from route.

        Args:
            congestion_levels: List of congestion strings (low, moderate, heavy, severe)

        Returns:
            Congestion summary with overall status and percentages
        """
        if not congestion_levels:
            return {"status": "unknown", "details": {}}

        total = len(congestion_levels)
        counts = {
            "low": congestion_levels.count("low"),
            "moderate": congestion_levels.count("moderate"),
            "heavy": congestion_levels.count("heavy"),
            "severe": congestion_levels.count("severe"),
        }

        # Determine overall status based on worst congestion
        if counts["severe"] > 0:
            status = "severe"
        elif counts["heavy"] > total * 0.3:
            status = "heavy"
        elif counts["moderate"] > total * 0.5:
            status = "moderate"
        else:
            status = "low"

        return {
            "status": status,
            "details": {
                "low_percent": round(counts["low"] / total * 100, 1),
                "moderate_percent": round(counts["moderate"] / total * 100, 1),
                "heavy_percent": round(counts["heavy"] / total * 100, 1),
                "severe_percent": round(counts["severe"] / total * 100, 1),
            },
        }

    async def geocode(self, address: str) -> tuple[float, float] | None:
        """Convert address to coordinates.

        Args:
            address: Address string

        Returns:
            (latitude, longitude) tuple or None if not found
        """
        from src.services.line_network import get_network

        station = get_network().station_coords(address)
        if station:
            logger.info(f"Using WMATA station coordinates for: {address}")
            return station

        logger.info(f"Geocoding address: {address}")

        if self.provider == "google":
            return await self._google_geocode(address)
        if self.provider == "mapbox":
            return await self._mapbox_geocode(address)
        raise ValueError(f"Unsupported provider: {self.provider}")

    async def _google_geocode(self, address: str) -> tuple[float, float] | None:
        """Geocode using Google Maps API."""
        try:
            response = await self.client.get(
                f"{self.base_url}/geocode/json",
                params={"address": address, "key": self.api_key},
            )
            response.raise_for_status()
            data = response.json()

            if data["status"] == "OK" and data["results"]:
                location = data["results"][0]["geometry"]["location"]
                return (location["lat"], location["lng"])
            return None
        except Exception as e:
            logger.error(f"Geocoding failed: {e}")
            return None

    async def _mapbox_geocode(self, address: str) -> tuple[float, float] | None:
        """Geocode using Mapbox API."""
        try:
            response = await self.client.get(
                f"{self.base_url}/geocoding/v5/mapbox.places/{quote(address, safe='')}.json",
                params={"access_token": self.api_key, "limit": 1},
            )
            response.raise_for_status()
            data = response.json()

            if data["features"]:
                coords = data["features"][0]["geometry"]["coordinates"]
                return (coords[1], coords[0])  # lon,lat -> lat,lon
            return None
        except Exception as e:
            logger.error(f"Geocoding failed: {e}")
            return None

    async def get_driving_directions(
        self,
        origin: tuple[float, float],
        destination: tuple[float, float],
    ) -> dict:
        """Get driving directions with live traffic data.

        This is a convenience method that calls get_directions with driving mode
        and ensures traffic data is included.

        Args:
            origin: Origin coordinates (lat, lon)
            destination: Destination coordinates (lat, lon)

        Returns:
            Route data with traffic-aware duration
        """
        return await self.get_directions(
            origin=origin,
            destination=destination,
            mode=TravelMode.DRIVING,
            departure_time="now",  # Request current traffic conditions
        )

    async def health_check(self) -> bool:
        """Check if mapping API is accessible.

        Returns:
            True if API is accessible, False otherwise
        """
        try:
            # Simple geocode test
            result = await self.geocode("Washington, DC")
            return result is not None
        except Exception as e:
            logger.error(f"Mapping API health check failed: {e}")
            return False


# Global mapping client instance
mapping_client = MappingClient()
