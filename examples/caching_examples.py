"""Examples of using Redis caching in Commutr.

This shows how to add caching to various APIs to improve performance
and reduce external API calls.
"""

import asyncio

from src.config import settings
from src.services.cache import cache_service, cached
from src.services.llm_wrapper import llm_wrapper
from src.services.prompt_manager import prompt_manager
from src.services.weather import WeatherClient
from src.services.wmata import WMATAClient

# Example 1: Caching Weather Data
# Weather doesn't change every second, so cache for 10 minutes


@cached(ttl=settings.cache_weather_ttl_seconds, key_prefix="weather")
async def get_weather_cached(lat: float, lon: float) -> dict:
    """Get weather with 10-minute cache.

    Args:
        lat: Latitude
        lon: Longitude

    Returns:
        Weather data dict
    """
    weather_client = WeatherClient(
        api_key=settings.weather_api_key,
        provider=settings.weather_provider,
    )

    weather_data = await weather_client.get_current_weather(lat, lon)

    return {
        "condition": weather_data.condition.value,
        "temperature_f": weather_data.temperature_f,
        "humidity": weather_data.humidity,
        "wind_speed_mph": weather_data.wind_speed_mph,
    }


# Example 2: Caching WMATA Status
# Metro status changes frequently but not every second


@cached(ttl=settings.cache_wmata_ttl_seconds, key_prefix="wmata:incidents")
async def get_metro_incidents_cached() -> list:
    """Get metro incidents with 1-minute cache.

    Returns:
        List of incident dicts
    """
    wmata_client = WMATAClient(api_key=settings.wmata_api_key)
    incidents_data = await wmata_client.get_rail_incidents()
    return incidents_data.get("Incidents", [])


# Example 3: Caching Station List
# Station list rarely changes, cache for 1 hour


@cached(ttl=3600, key_prefix="wmata:stations")
async def get_all_stations_cached() -> dict:
    """Get all metro stations with 1-hour cache.

    Returns:
        Stations data dict
    """
    wmata_client = WMATAClient(api_key=settings.wmata_api_key)
    return await wmata_client.get_all_stations()


# Example 4: LLM Response Caching
# Same question within 5 minutes gets cached response


async def get_route_recommendation_cached(
    origin: str,
    destination: str,
    arrival_time: str,
) -> dict:
    """Get route recommendation with LLM caching.

    Args:
        origin: Origin address
        destination: Destination address
        arrival_time: Desired arrival time

    Returns:
        LLM response with recommendation
    """
    # Get formatted prompt
    messages = prompt_manager.get_messages(
        "route_optimization",
        origin=origin,
        destination=destination,
        arrival_time=arrival_time,
        current_time="8:00 AM",
        weather_condition="Clear",
        temperature_f=65,
        incident_count=0,
    )

    # Use cached LLM call
    # Same prompt within 5 minutes returns cached response
    response = await llm_wrapper.chat_completion_cached(
        messages=messages,
        temperature=0.3,
        request_id=f"route-{origin}-{destination}",
        use_cache=True,  # Enable caching
    )

    print(f"Response from cache: {response.get('from_cache', False)}")
    return response


# Example 5: Custom Cache Key Function


def route_cache_key(origin: str, destination: str, **kwargs) -> str:
    """Custom cache key for route requests.

    Args:
        origin: Origin address
        destination: Destination address

    Returns:
        Cache key string
    """
    # Normalize addresses for better cache hits
    origin_norm = origin.lower().strip()
    dest_norm = destination.lower().strip()
    return f"{origin_norm}-{dest_norm}"


@cached(
    ttl=300,
    key_prefix="route:complete",
    key_func=route_cache_key,
)
async def calculate_route_cached(origin: str, destination: str) -> dict:
    """Calculate route with custom cache key.

    This will cache routes for 5 minutes, and "Pentagon City" vs
    "pentagon city" will be treated as the same (cache hit).

    Args:
        origin: Origin address
        destination: Destination address

    Returns:
        Route calculation result
    """
    from src.services.station_finder import StationFinder

    StationFinder()

    # This is just an example - real implementation would be more complex
    return {
        "origin": origin,
        "destination": destination,
        "estimated_time": 45,
        "line": "BL",
    }


# Example 6: Cache Invalidation


async def invalidate_metro_cache():
    """Invalidate all metro-related cache entries.

    Call this when you know metro status has changed significantly.
    """
    # Delete all keys matching pattern
    deleted = await cache_service.delete_pattern("wmata:*")
    print(f"Invalidated {deleted} metro cache entries")


async def invalidate_weather_cache():
    """Invalidate weather cache.

    Call this during severe weather changes.
    """
    deleted = await cache_service.delete_pattern("weather:*")
    print(f"Invalidated {deleted} weather cache entries")


async def invalidate_bus_cache():
    """Invalidate bus cache.

    Call this after bus schedule changes or service updates.
    """
    deleted = await cache_service.delete_pattern("bus:*")
    print(f"Invalidated {deleted} bus cache entries")


# Example 7: Bus Route Caching


@cached(ttl=settings.cache_bus_ttl_seconds, key_prefix="bus:stops")
async def get_bus_stops_cached(route_id: str) -> dict:
    """Get bus stops with 2-minute cache.

    Args:
        route_id: WMATA route ID

    Returns:
        Bus stops data
    """
    from src.services.bus_finder import BusRouteFinder

    BusRouteFinder()
    # Note: This would use the WMATA client under the hood
    # Caching reduces API calls for frequently checked routes
    return {"route_id": route_id, "stops": []}  # Simplified example


@cached(ttl=settings.cache_bus_ttl_seconds, key_prefix="bus:predictions")
async def get_bus_predictions_cached(stop_id: str) -> list:
    """Get real-time bus predictions with 2-minute cache.

    Args:
        stop_id: WMATA bus stop ID

    Returns:
        List of bus predictions
    """
    from src.services.bus_finder import BusRouteFinder

    bus_finder = BusRouteFinder()
    return await bus_finder.get_bus_predictions(stop_id)


# Example 8: Conditional Caching


async def get_route_with_conditional_cache(
    origin: str,
    destination: str,
    force_fresh: bool = False,
) -> dict:
    """Get route with option to force fresh calculation.

    Args:
        origin: Origin address
        destination: Destination address
        force_fresh: If True, bypass cache

    Returns:
        Route data
    """
    cache_key = f"route:{origin}-{destination}"

    # Skip cache if force_fresh
    if not force_fresh:
        cached_route = await cache_service.get(cache_key)
        if cached_route:
            print("Returning cached route")
            return cached_route

    # Calculate fresh route
    print("Calculating fresh route")
    route = await calculate_route_cached(origin, destination)

    # Cache for 5 minutes
    if not force_fresh:
        await cache_service.set(cache_key, route, ttl=300)

    return route


async def main():
    """Run caching examples."""
    print("Redis Caching Examples\n" + "=" * 60)

    # Connect to Redis
    await cache_service.connect()

    # Example 1: Weather caching
    print("\n1. Weather Caching (10min TTL)")
    print("-" * 60)
    weather1 = await get_weather_cached(38.8977, -77.0365)
    print(f"First call: {weather1}")
    weather2 = await get_weather_cached(38.8977, -77.0365)
    print(f"Second call (cached): {weather2}")

    # Example 2: Metro incidents
    print("\n2. Metro Incidents Caching (1min TTL)")
    print("-" * 60)
    incidents = await get_metro_incidents_cached()
    print(f"Incidents: {len(incidents)}")

    # Example 3: Station list
    print("\n3. Station List Caching (1hour TTL)")
    print("-" * 60)
    stations = await get_all_stations_cached()
    station_count = len(stations.get("Stations", []))
    print(f"Stations: {station_count}")

    # Example 4: LLM caching
    print("\n4. LLM Response Caching (5min TTL)")
    print("-" * 60)
    route1 = await get_route_recommendation_cached(
        "Pentagon City",
        "Reston Town Center",
        "9:00 AM",
    )
    print(f"First LLM call: from_cache={route1.get('from_cache')}")

    route2 = await get_route_recommendation_cached(
        "Pentagon City",
        "Reston Town Center",
        "9:00 AM",
    )
    print(f"Second LLM call: from_cache={route2.get('from_cache')}")

    # Example 5: Cache stats
    print("\n5. Cache Statistics")
    print("-" * 60)
    stats = await cache_service.get_stats()
    print(f"Total keys: {stats.get('total_keys')}")
    print(f"Hit rate: {stats.get('hit_rate')}%")
    print(f"Memory used: {stats.get('used_memory_human')}")

    # Example 6: Cache invalidation
    print("\n6. Cache Invalidation")
    print("-" * 60)
    await invalidate_weather_cache()

    # Example 7: Bus route caching
    print("\n7. Bus Route Caching (2min TTL)")
    print("-" * 60)
    # Note: This requires valid stop IDs from WMATA API
    # bus_predictions = await get_bus_predictions_cached("1001195")
    # print(f"Bus predictions: {len(bus_predictions)}")
    print("Bus caching configured with 2-minute TTL")
    print("Use get_bus_predictions_cached(stop_id) for cached predictions")

    # Example 8: Conditional caching
    print("\n8. Conditional Caching")
    print("-" * 60)
    await get_route_with_conditional_cache(
        "Arlington",
        "Reston",
        force_fresh=False,
    )
    await get_route_with_conditional_cache(
        "Arlington",
        "Reston",
        force_fresh=True,
    )

    # Example 9: Cache invalidation
    print("\n9. Bus Cache Invalidation")
    print("-" * 60)
    await invalidate_bus_cache()

    # Cleanup
    await cache_service.disconnect()
    print("\n" + "=" * 60)
    print("Examples complete!")


if __name__ == "__main__":
    asyncio.run(main())
