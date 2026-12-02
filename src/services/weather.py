"""Weather API client for weather data."""

import logging
from enum import Enum

import httpx

from src.config import settings
from src.utils.circuit_breaker import circuit_breaker

logger = logging.getLogger(__name__)


class WeatherCondition(str, Enum):
    """Weather condition categories."""

    CLEAR = "clear"
    CLOUDY = "cloudy"
    RAIN = "rain"
    SNOW = "snow"
    STORM = "storm"
    FOG = "fog"


class WeatherClient:
    """Client for fetching weather data."""

    def __init__(self, api_key: str | None = None, provider: str | None = None):
        """Initialize weather client.

        Args:
            api_key: Weather API key. If not provided, uses settings.weather_api_key
            provider: Weather provider ('openweathermap' or 'nws')
        """
        self.api_key = api_key or settings.weather_api_key
        self.provider = provider or settings.weather_provider

        if self.provider == "openweathermap":
            self.base_url = "https://api.openweathermap.org/data/2.5"
        elif self.provider == "nws":
            self.base_url = "https://api.weather.gov"
        else:
            raise ValueError(f"Unsupported weather provider: {self.provider}")

        self.client = httpx.AsyncClient(timeout=30.0, follow_redirects=True)

    async def close(self):
        """Close the HTTP client."""
        await self.client.aclose()

    async def get_current_weather(self, lat: float, lon: float) -> dict:
        """Get current weather for coordinates.

        Args:
            lat: Latitude
            lon: Longitude

        Returns:
            Dictionary with current weather data
        """
        logger.info(f"Fetching current weather for {lat}, {lon}")

        if self.provider == "openweathermap":
            return await self._get_openweathermap_current(lat, lon)
        if self.provider == "nws":
            return await self._get_nws_current(lat, lon)
        raise ValueError(f"Unsupported provider: {self.provider}")

    @circuit_breaker(name="weather_api", failure_threshold=3, timeout=300.0)
    async def _get_openweathermap_current(self, lat: float, lon: float) -> dict:
        """Get current weather from OpenWeatherMap.
        Protected by circuit breaker - if weather API fails 3 times, circuit opens for 5 minutes.

        Args:
            lat: Latitude
            lon: Longitude

        Returns:
            Normalized weather data
        """
        try:
            response = await self.client.get(
                f"{self.base_url}/weather",
                params={
                    "lat": lat,
                    "lon": lon,
                    "appid": self.api_key,
                    "units": "imperial",  # Fahrenheit
                },
            )
            response.raise_for_status()
            data = response.json()

            # Normalize the response
            return {
                "temperature_f": data["main"]["temp"],
                "feels_like_f": data["main"]["feels_like"],
                "condition": self._parse_openweather_condition(data["weather"][0]["main"]),
                "description": data["weather"][0]["description"],
                "humidity_percent": data["main"]["humidity"],
                "wind_speed_mph": data["wind"]["speed"],
                "precipitation_probability": 0,  # Current weather doesn't include this
                "raw": data,
            }
        except httpx.HTTPError as e:
            logger.error(f"OpenWeatherMap API request failed: {e}")
            raise

    @circuit_breaker(name="weather_api", failure_threshold=3, timeout=300.0)
    async def _get_nws_current(self, lat: float, lon: float) -> dict:
        """Get current weather from National Weather Service.
        Protected by circuit breaker - if weather API fails 3 times, circuit opens for 5 minutes.

        Args:
            lat: Latitude
            lon: Longitude

        Returns:
            Normalized weather data
        """
        try:
            # NWS requires two API calls: first to get grid point, then to get weather
            points_response = await self.client.get(
                f"{self.base_url}/points/{lat:.4f},{lon:.4f}",
                headers={"User-Agent": "Commutr/0.1.0"},
            )
            points_response.raise_for_status()
            points_data = points_response.json()

            forecast_url = points_data["properties"]["forecastHourly"]
            forecast_response = await self.client.get(
                forecast_url,
                headers={"User-Agent": "Commutr/0.1.0"},
            )
            forecast_response.raise_for_status()
            forecast_data = forecast_response.json()

            current = forecast_data["properties"]["periods"][0]

            return {
                "temperature_f": current["temperature"],
                "feels_like_f": current["temperature"],  # NWS doesn't provide feels-like
                "condition": self._parse_nws_condition(current["shortForecast"]),
                "description": current["shortForecast"],
                "humidity_percent": current.get("relativeHumidity", {}).get("value", 0),
                "wind_speed_mph": float(current["windSpeed"].split()[0]),
                "precipitation_probability": current.get("probabilityOfPrecipitation", {}).get(
                    "value", 0
                ),
                "raw": current,
            }
        except httpx.HTTPError as e:
            logger.error(f"NWS API request failed: {e}")
            raise

    def _parse_openweather_condition(self, condition: str) -> WeatherCondition:
        """Parse OpenWeatherMap condition to WeatherCondition enum.

        Args:
            condition: OpenWeatherMap condition string

        Returns:
            WeatherCondition enum value
        """
        condition_lower = condition.lower()
        if "clear" in condition_lower or "sun" in condition_lower:
            return WeatherCondition.CLEAR
        if "rain" in condition_lower or "drizzle" in condition_lower:
            return WeatherCondition.RAIN
        if "snow" in condition_lower:
            return WeatherCondition.SNOW
        if "thunder" in condition_lower or "storm" in condition_lower:
            return WeatherCondition.STORM
        if "fog" in condition_lower or "mist" in condition_lower:
            return WeatherCondition.FOG
        return WeatherCondition.CLOUDY

    def _parse_nws_condition(self, forecast: str) -> WeatherCondition:
        """Parse NWS forecast to WeatherCondition enum.

        Args:
            forecast: NWS forecast string

        Returns:
            WeatherCondition enum value
        """
        forecast_lower = forecast.lower()
        if "clear" in forecast_lower or "sunny" in forecast_lower:
            return WeatherCondition.CLEAR
        if "rain" in forecast_lower or "shower" in forecast_lower:
            return WeatherCondition.RAIN
        if "snow" in forecast_lower:
            return WeatherCondition.SNOW
        if "thunder" in forecast_lower or "storm" in forecast_lower:
            return WeatherCondition.STORM
        if "fog" in forecast_lower:
            return WeatherCondition.FOG
        return WeatherCondition.CLOUDY

    def calculate_weather_penalty(self, weather_data: dict) -> float:
        """Calculate weather penalty for route scoring.

        Args:
            weather_data: Normalized weather data

        Returns:
            Penalty multiplier (1.0 = no penalty, >1.0 = worse conditions)
        """
        penalty = 1.0
        condition = weather_data["condition"]
        temp = weather_data["temperature_f"]

        # Precipitation penalties
        if condition == WeatherCondition.RAIN:
            penalty *= 1.3  # 30% penalty for rain
        elif condition == WeatherCondition.SNOW:
            penalty *= 1.5  # 50% penalty for snow
        elif condition == WeatherCondition.STORM:
            penalty *= 1.8  # 80% penalty for storms

        # Temperature penalties
        if temp < 32:  # Freezing
            penalty *= 1.2
        elif temp > 95:  # Very hot
            penalty *= 1.15

        # Wind penalty
        wind_speed = weather_data.get("wind_speed_mph", 0)
        if wind_speed > 20:
            penalty *= 1.1

        return penalty

    async def get_forecast(self, lat: float, lon: float, hours: int = 12) -> dict:
        """Get hourly forecast for coordinates.

        Args:
            lat: Latitude
            lon: Longitude
            hours: Number of hours to forecast (default 12)

        Returns:
            Dictionary with forecast data
        """
        logger.info(f"Fetching {hours}hr forecast for {lat}, {lon}")

        if self.provider == "openweathermap":
            return await self._get_openweathermap_forecast(lat, lon, hours)
        if self.provider == "nws":
            return await self._get_nws_forecast(lat, lon, hours)
        raise ValueError(f"Unsupported provider: {self.provider}")

    async def _get_openweathermap_forecast(self, lat: float, lon: float, hours: int) -> dict:
        """Get hourly forecast from OpenWeatherMap.

        Args:
            lat: Latitude
            lon: Longitude
            hours: Number of hours

        Returns:
            Normalized forecast data
        """
        try:
            response = await self.client.get(
                f"{self.base_url}/forecast",
                params={
                    "lat": lat,
                    "lon": lon,
                    "appid": self.api_key,
                    "units": "imperial",
                    "cnt": min(hours, 40),  # OpenWeatherMap limits to 40 3-hour periods
                },
            )
            response.raise_for_status()
            data = response.json()

            # Parse forecast periods
            periods = []
            for item in data["list"][:hours]:
                periods.append(
                    {
                        "timestamp": item["dt"],
                        "temperature_f": item["main"]["temp"],
                        "feels_like_f": item["main"]["feels_like"],
                        "condition": self._parse_openweather_condition(item["weather"][0]["main"]),
                        "description": item["weather"][0]["description"],
                        "precipitation_probability": item.get("pop", 0)
                        * 100,  # Convert 0-1 to 0-100
                        "wind_speed_mph": item["wind"]["speed"],
                        "humidity_percent": item["main"]["humidity"],
                    }
                )

            return {
                "location": f"{lat}, {lon}",
                "periods": periods,
                "raw": data,
            }

        except httpx.HTTPError as e:
            logger.error(f"OpenWeatherMap forecast API request failed: {e}")
            raise

    async def _get_nws_forecast(self, lat: float, lon: float, hours: int) -> dict:
        """Get hourly forecast from National Weather Service.

        Args:
            lat: Latitude
            lon: Longitude
            hours: Number of hours

        Returns:
            Normalized forecast data
        """
        try:
            # Get grid point
            points_response = await self.client.get(
                f"{self.base_url}/points/{lat:.4f},{lon:.4f}",
                headers={"User-Agent": "Commutr/0.1.0"},
            )
            points_response.raise_for_status()
            points_data = points_response.json()

            # Get hourly forecast
            forecast_url = points_data["properties"]["forecastHourly"]
            forecast_response = await self.client.get(
                forecast_url,
                headers={"User-Agent": "Commutr/0.1.0"},
            )
            forecast_response.raise_for_status()
            forecast_data = forecast_response.json()

            # Parse forecast periods
            periods = []
            for period in forecast_data["properties"]["periods"][:hours]:
                periods.append(
                    {
                        "timestamp": period["number"],  # NWS uses period number
                        "temperature_f": period["temperature"],
                        "feels_like_f": period["temperature"],
                        "condition": self._parse_nws_condition(period["shortForecast"]),
                        "description": period["shortForecast"],
                        "precipitation_probability": period.get(
                            "probabilityOfPrecipitation", {}
                        ).get("value", 0),
                        "wind_speed_mph": float(period["windSpeed"].split()[0])
                        if period.get("windSpeed")
                        else 0,
                        "humidity_percent": period.get("relativeHumidity", {}).get("value", 0),
                    }
                )

            return {
                "location": f"{lat}, {lon}",
                "periods": periods,
                "raw": forecast_data,
            }

        except httpx.HTTPError as e:
            logger.error(f"NWS forecast API request failed: {e}")
            raise

    async def get_commute_weather_analysis(
        self,
        lat: float,
        lon: float,
        commute_duration_minutes: int = 45,
    ) -> dict:
        """Get weather analysis specific to a commute.

        Args:
            lat: Latitude of commute location
            lon: Longitude of commute location
            commute_duration_minutes: Expected commute duration

        Returns:
            Dictionary with commute-specific weather analysis
        """
        logger.info(f"Analyzing commute weather for {lat}, {lon}")

        try:
            # Get current weather
            current = await self.get_current_weather(lat, lon)

            # Get forecast for commute duration
            forecast_hours = max(1, commute_duration_minutes // 60 + 1)
            forecast = await self.get_forecast(lat, lon, hours=forecast_hours)

            # Analyze conditions
            condition = current["condition"]
            temp = current["temperature_f"]
            feels_like = current["feels_like_f"]
            precip_prob = (
                forecast["periods"][0]["precipitation_probability"] if forecast["periods"] else 0
            )

            # Determine impact on different transportation modes
            bike_impact = self._analyze_bike_impact(current, precip_prob)
            walk_impact = self._analyze_walk_impact(current, precip_prob)
            metro_impact = self._analyze_metro_impact(current)

            # Overall recommendation
            if condition in [WeatherCondition.STORM, WeatherCondition.SNOW]:
                recommendation = "Severe weather - prefer Metro or drive"
            elif condition == WeatherCondition.RAIN and precip_prob > 70:
                recommendation = "Rain likely - Metro recommended, driving acceptable"
            elif temp < 32 or temp > 95:
                recommendation = "Extreme temperature - prefer Metro or drive"
            elif condition == WeatherCondition.CLEAR and temp > 50 and temp < 85:
                recommendation = "Excellent weather - all modes suitable, bike/walk ideal"
            else:
                recommendation = "Good weather - all transportation modes acceptable"

            return {
                "current_condition": condition.value,
                "description": current["description"],
                "temperature_f": temp,
                "feels_like_f": feels_like,
                "precipitation_probability": precip_prob,
                "wind_speed_mph": current["wind_speed_mph"],
                "humidity_percent": current["humidity_percent"],
                "bike_impact": bike_impact,
                "walk_impact": walk_impact,
                "metro_impact": metro_impact,
                "recommendation": recommendation,
                "weather_penalty": self.calculate_weather_penalty(current),
            }

        except Exception as e:
            logger.error(f"Error analyzing commute weather: {e}")
            return {
                "error": str(e),
                "recommendation": "Weather data unavailable - proceed with caution",
            }

    def _analyze_bike_impact(self, weather: dict, precip_prob: float) -> dict:
        """Analyze weather impact on biking.

        Args:
            weather: Current weather data
            precip_prob: Precipitation probability

        Returns:
            Impact analysis for biking
        """
        condition = weather["condition"]
        temp = weather["temperature_f"]
        wind = weather["wind_speed_mph"]

        if condition == WeatherCondition.STORM:
            return {"status": "not_recommended", "reason": "Thunderstorms - unsafe for biking"}
        if condition == WeatherCondition.SNOW:
            return {"status": "not_recommended", "reason": "Snow - hazardous road conditions"}
        if condition == WeatherCondition.RAIN or precip_prob > 70:
            return {"status": "poor", "reason": "Rain - reduced visibility and traction"}
        if temp < 32:
            return {"status": "poor", "reason": "Freezing temperatures - risk of ice"}
        if temp > 95:
            return {"status": "fair", "reason": "Very hot - increased exertion risk"}
        if wind > 20:
            return {"status": "fair", "reason": "Strong winds - increased effort required"}
        if temp >= 50 and temp <= 85 and condition == WeatherCondition.CLEAR:
            return {"status": "excellent", "reason": "Ideal conditions for biking"}
        return {"status": "good", "reason": "Acceptable conditions for biking"}

    def _analyze_walk_impact(self, weather: dict, precip_prob: float) -> dict:
        """Analyze weather impact on walking.

        Args:
            weather: Current weather data
            precip_prob: Precipitation probability

        Returns:
            Impact analysis for walking
        """
        condition = weather["condition"]
        temp = weather["temperature_f"]

        if condition == WeatherCondition.STORM:
            return {"status": "not_recommended", "reason": "Thunderstorms - seek shelter"}
        if condition == WeatherCondition.SNOW:
            return {"status": "poor", "reason": "Snow - slippery conditions"}
        if condition == WeatherCondition.RAIN or precip_prob > 70:
            return {"status": "fair", "reason": "Rain - bring umbrella"}
        if temp < 20:
            return {"status": "poor", "reason": "Extreme cold - limit exposure"}
        if temp > 95:
            return {"status": "fair", "reason": "Very hot - stay hydrated"}
        if temp >= 50 and temp <= 80:
            return {"status": "excellent", "reason": "Comfortable walking conditions"}
        return {"status": "good", "reason": "Acceptable walking conditions"}

    def _analyze_metro_impact(self, weather: dict) -> dict:
        """Analyze weather impact on Metro.

        Args:
            weather: Current weather data

        Returns:
            Impact analysis for Metro
        """
        condition = weather["condition"]

        # Metro is mostly weather-independent, but extreme weather can affect service
        if condition == WeatherCondition.STORM:
            return {"status": "fair", "reason": "Possible delays due to severe weather"}
        if condition == WeatherCondition.SNOW:
            return {"status": "good", "reason": "May have minor delays; safer than driving"}
        return {"status": "excellent", "reason": "Weather has minimal impact on Metro"}

    async def health_check(self) -> bool:
        """Check if weather API is accessible.

        Returns:
            True if API is accessible, False otherwise
        """
        try:
            # Use DC coordinates for health check
            await self.get_current_weather(38.9072, -77.0369)
            return True
        except Exception as e:
            logger.error(f"Weather API health check failed: {e}")
            return False


# Global weather client instance
weather_client = WeatherClient()
