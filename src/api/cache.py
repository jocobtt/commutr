"""API endpoints for cache management and monitoring."""

import logging

from fastapi import APIRouter, Query

from src.services.cache import cache_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/cache", tags=["cache"])


@router.get("/stats")
async def get_cache_stats():
    """Get cache statistics.

    Returns:
        Cache statistics including hit rate, memory usage, total keys
    """
    stats = await cache_service.get_stats()
    return stats


@router.get("/health")
async def get_cache_health():
    """Get cache health status.

    Returns:
        Health status with connection info
    """
    stats = await cache_service.get_stats()

    if not stats.get("connected"):
        return {
            "status": "unhealthy",
            "message": "Not connected to Redis",
            "error": stats.get("error"),
        }

    # Consider unhealthy if hit rate is very low (< 10%)
    hit_rate = stats.get("hit_rate", 0)
    is_healthy = (
        hit_rate > 10 or stats.get("total_keys", 0) < 10
    )  # Allow low hit rate if cache is new

    return {
        "status": "healthy" if is_healthy else "degraded",
        "hit_rate": hit_rate,
        "total_keys": stats.get("total_keys", 0),
        "memory_used": stats.get("used_memory_human"),
    }


@router.post("/clear")
async def clear_cache_pattern(
    pattern: str = Query(..., description="Pattern to match (e.g., 'weather:*')"),
):
    """Clear cache entries matching a pattern.

    Args:
        pattern: Redis key pattern to match

    Returns:
        Number of keys deleted

    Example:
        POST /api/v1/cache/clear?pattern=weather:*
    """
    deleted = await cache_service.delete_pattern(pattern)

    logger.info(f"Cache cleared: pattern='{pattern}', deleted={deleted}")

    return {
        "success": True,
        "pattern": pattern,
        "keys_deleted": deleted,
    }


@router.post("/clear-all")
async def clear_all_cache():
    """Clear all cache entries.

    ⚠️  Use with caution - this removes ALL cached data.

    Returns:
        Success status
    """
    success = await cache_service.clear()

    if success:
        logger.warning("ALL cache entries cleared")
        return {
            "success": True,
            "message": "All cache entries cleared",
        }
    return {
        "success": False,
        "message": "Failed to clear cache",
    }


@router.delete("/key/{key}")
async def delete_cache_key(key: str):
    """Delete a specific cache key.

    Args:
        key: Cache key to delete

    Returns:
        Success status

    Example:
        DELETE /api/v1/cache/key/weather:abc123
    """
    deleted = await cache_service.delete(key)

    return {
        "success": deleted,
        "key": key,
        "deleted": deleted,
    }


@router.post("/invalidate/weather")
async def invalidate_weather_cache():
    """Invalidate all weather cache entries.

    Useful when weather changes significantly.

    Returns:
        Number of entries invalidated
    """
    deleted = await cache_service.delete_pattern("weather:*")

    logger.info(f"Weather cache invalidated: {deleted} entries")

    return {
        "success": True,
        "cache_type": "weather",
        "keys_deleted": deleted,
    }


@router.post("/invalidate/wmata")
async def invalidate_wmata_cache():
    """Invalidate all WMATA cache entries.

    Useful after major metro incidents or schedule changes.

    Returns:
        Number of entries invalidated
    """
    deleted = await cache_service.delete_pattern("wmata:*")

    logger.info(f"WMATA cache invalidated: {deleted} entries")

    return {
        "success": True,
        "cache_type": "wmata",
        "keys_deleted": deleted,
    }


@router.post("/invalidate/llm")
async def invalidate_llm_cache():
    """Invalidate all LLM response cache entries.

    Useful after prompt changes or model updates.

    Returns:
        Number of entries invalidated
    """
    deleted = await cache_service.delete_pattern("llm:*")

    logger.info(f"LLM cache invalidated: {deleted} entries")

    return {
        "success": True,
        "cache_type": "llm",
        "keys_deleted": deleted,
    }


@router.post("/invalidate/routes")
async def invalidate_routes_cache():
    """Invalidate all route calculation cache entries.

    Useful after routing logic changes.

    Returns:
        Number of entries invalidated
    """
    deleted = await cache_service.delete_pattern("route:*")

    logger.info(f"Routes cache invalidated: {deleted} entries")

    return {
        "success": True,
        "cache_type": "routes",
        "keys_deleted": deleted,
    }


@router.post("/invalidate/bus")
async def invalidate_bus_cache():
    """Invalidate all bus route and stop cache entries.

    Useful after bus schedule changes or service updates.

    Returns:
        Number of entries invalidated
    """
    deleted = await cache_service.delete_pattern("bus:*")

    logger.info(f"Bus cache invalidated: {deleted} entries")

    return {
        "success": True,
        "cache_type": "bus",
        "keys_deleted": deleted,
    }


@router.post("/warm")
async def warm_cache():
    """Warm cache with common queries.

    Pre-populates cache with frequently used data.

    Returns:
        Number of entries added to cache
    """
    # This is a placeholder - implement based on your common queries
    logger.info("Cache warming requested (not yet implemented)")

    return {
        "success": True,
        "message": "Cache warming not yet implemented",
        "entries_added": 0,
    }
