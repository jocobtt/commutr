"""Helper functions for South Arlington to Reston commute using WMATA."""

import logging
from typing import Any

from src.services.wmata import LINE_CODES, STATION_CODES, wmata_client

logger = logging.getLogger(__name__)


class SouthArlingtonToRestonHelper:
    """
    Helper class for the specific South Arlington to Reston commute.

    Provides high-level methods for:
    - Getting Silver Line status
    - Finding best boarding station
    - Calculating route details
    - Checking delays specific to this route
    """

    def __init__(self):
        self.client = wmata_client
        # Primary stations for this commute
        self.origin_stations = {
            "Pentagon City": STATION_CODES["pentagon_city"],
            "Rosslyn": STATION_CODES["rosslyn"],
        }
        self.destination_stations = {
            "Wiehle-Reston East": STATION_CODES["wiehle_reston_east"],
            "Reston Town Center": STATION_CODES["reston_town_center"],
        }

    async def get_silver_line_status(self) -> dict[str, Any]:
        """
        Get comprehensive Silver Line status for the commute.

        Returns:
            Dict with:
            - Overall line status
            - Incidents affecting Silver Line
            - Next trains from key stations
        """
        logger.info("Getting Silver Line status for South Arlington to Reston")

        # Check for delays/incidents
        status = await self.client.check_line_status(LINE_CODES["silver"])

        # Get next trains from origin stations
        origin_trains = {}
        for station_name, station_code in self.origin_stations.items():
            try:
                trains = await self.client.get_next_trains_for_line(
                    station_code, LINE_CODES["silver"], limit=3
                )
                origin_trains[station_name] = [
                    {
                        "destination": train.get("DestinationName"),
                        "minutes": train.get("Min"),
                        "cars": train.get("Car"),
                    }
                    for train in trains
                ]
            except Exception as e:
                logger.warning(f"Could not get predictions for {station_name}: {e}")
                origin_trains[station_name] = []

        return {
            **status,
            "next_trains": origin_trains,
            "recommendation": self._get_station_recommendation(origin_trains, status),
        }

    def _get_station_recommendation(self, trains: dict[str, list], status: dict[str, Any]) -> str:
        """
        Recommend which station to use based on train times.

        Args:
            trains: Next trains from each station
            status: Line status information

        Returns:
            Recommendation string
        """
        # If there are delays, mention them
        if status.get("status") == "delays":
            delay_note = f"Note: {status['incident_count']} incident(s) on Silver Line. "
        else:
            delay_note = ""

        # Find station with soonest train
        best_station = None
        best_time = float("inf")

        for station, train_list in trains.items():
            if train_list and len(train_list) > 0:
                first_train = train_list[0]
                minutes = first_train.get("minutes", "")
                # Handle "BRD" (boarding), "ARR" (arriving), or numeric values
                if minutes in {"BRD", "ARR"}:
                    time_val = 0
                elif minutes and minutes.isdigit():
                    time_val = int(minutes)
                else:
                    continue

                if time_val < best_time:
                    best_time = time_val
                    best_station = station

        if best_station:
            return f"{delay_note}Best option: {best_station} - train in {best_time} min"
        return f"{delay_note}No train predictions available. Check station displays."

    async def get_route_details(
        self, from_station: str = "Pentagon City", to_station: str = "Wiehle-Reston East"
    ) -> dict[str, Any]:
        """
        Get detailed route information between stations.

        Args:
            from_station: Origin station name
            to_station: Destination station name

        Returns:
            Route details with all intermediate stops
        """
        from_code = self.origin_stations.get(from_station, STATION_CODES["pentagon_city"])
        to_code = self.destination_stations.get(to_station, STATION_CODES["wiehle_reston_east"])

        logger.info(f"Getting route from {from_station} to {to_station}")

        path_data = await self.client.get_path_between_stations(from_code, to_code)
        path = path_data.get("Path", [])

        if not path:
            return {"error": "No route found"}

        return {
            "from": from_station,
            "to": to_station,
            "stops": [
                {
                    "name": stop.get("StationName"),
                    "code": stop.get("StationCode"),
                    "line": stop.get("LineCode"),
                }
                for stop in path
            ],
            "total_stops": len(path),
            "estimated_time_minutes": len(path) * 2,  # Rough estimate: 2 min per stop
        }

    async def get_next_departure_time(self, from_station: str = "Pentagon City") -> dict[str, Any]:
        """
        Get the next Silver Line train departure from a station.

        Args:
            from_station: Origin station name

        Returns:
            Next train information
        """
        station_code = self.origin_stations.get(from_station, STATION_CODES["pentagon_city"])

        trains = await self.client.get_next_trains_for_line(
            station_code, LINE_CODES["silver"], limit=1
        )

        if not trains:
            return {
                "station": from_station,
                "error": "No trains found",
            }

        next_train = trains[0]
        return {
            "station": from_station,
            "destination": next_train.get("DestinationName"),
            "minutes": next_train.get("Min"),
            "cars": next_train.get("Car"),
            "recommendation": f"Board Silver Line in {next_train.get('Min')} minutes",
        }

    async def check_delays_for_commute(self) -> dict[str, Any]:
        """
        Check if there are any delays affecting the South Arlington to Reston commute.

        Returns:
            Delay information and impact assessment
        """
        status = await self.client.check_line_status(LINE_CODES["silver"])

        incidents = status.get("incidents", [])

        if not incidents:
            return {
                "has_delays": False,
                "message": "No delays on Silver Line - normal service",
                "impact": "none",
            }

        # Analyze impact
        delay_descriptions = [inc.get("description", "") for inc in incidents]

        return {
            "has_delays": True,
            "incident_count": len(incidents),
            "descriptions": delay_descriptions,
            "impact": "moderate" if len(incidents) == 1 else "significant",
            "message": f"{len(incidents)} incident(s) on Silver Line. Consider alternate routes.",
        }

    async def get_commute_summary(self) -> dict[str, Any]:
        """
        Get a complete summary of the current commute situation.

        Returns:
            Comprehensive commute information
        """
        logger.info("Generating commute summary")

        # Get all relevant information
        line_status = await self.get_silver_line_status()
        delays = await self.check_delays_for_commute()
        route = await self.get_route_details()

        return {
            "line_status": line_status.get("status"),
            "delays": delays,
            "next_trains": line_status.get("next_trains", {}),
            "recommendation": line_status.get("recommendation"),
            "route": route,
            "timestamp": line_status.get("timestamp", ""),
        }


# Global helper instance
arlington_reston_helper = SouthArlingtonToRestonHelper()
