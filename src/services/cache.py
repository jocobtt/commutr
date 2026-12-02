"""Redis-based caching service with smart invalidation."""

import functools
import hashlib
import json
import logging
from collections.abc import Callable
from typing import Any

import redis.asyncio as redis
from redis.exceptions import ConnectionError, RedisError

from src.config import settings

logger = logging.getLogger(__name__)


class CacheService:
    """Redis-based cache service with async support."""

    def __init__(self):
        """Initialize Redis connection pool."""
        self._client: redis.Redis | None = None
        self._connected = False

    async def connect(self):
        """Connect to Redis server."""
        if self._connected:
            return

        try:
            self._client = redis.Redis(
                host=settings.redis_host,
                port=settings.redis_port,
                db=settings.redis_db,
                password=settings.redis_password if settings.redis_password else None,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_keepalive=True,
                health_check_interval=30,
            )

            # Test connection
            await self._client.ping()
            self._connected = True
            logger.info(f"Connected to Redis at {settings.redis_host}:{settings.redis_port}")

        except ConnectionError as e:
            logger.error(f"Failed to connect to Redis: {e}")
            logger.warning("Cache will be disabled - operations will proceed without caching")
            self._client = None
            self._connected = False
        except Exception as e:
            logger.error(f"Unexpected error connecting to Redis: {e}")
            self._client = None
            self._connected = False

    async def disconnect(self):
        """Close Redis connection."""
        if self._client:
            await self._client.close()
            self._connected = False
            logger.info("Disconnected from Redis")

    async def get(self, key: str) -> Any | None:
        """Get value from cache.

        Args:
            key: Cache key

        Returns:
            Cached value or None if not found/cache disabled
        """
        if not self._connected or not self._client:
            return None

        try:
            value = await self._client.get(key)
            if value:
                logger.debug(f"Cache HIT: {key}")
                return json.loads(value)
            logger.debug(f"Cache MISS: {key}")
            return None
        except RedisError as e:
            logger.warning(f"Redis get error for key '{key}': {e}")
            return None
        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error for key '{key}': {e}")
            return None

    async def set(
        self,
        key: str,
        value: Any,
        ttl: int | None = None,
    ) -> bool:
        """Set value in cache.

        Args:
            key: Cache key
            value: Value to cache (must be JSON-serializable)
            ttl: Time-to-live in seconds (default: from settings)

        Returns:
            True if successful, False otherwise
        """
        if not self._connected or not self._client:
            return False

        try:
            serialized = json.dumps(value)
            ttl_seconds = ttl or settings.cache_ttl_seconds

            await self._client.setex(key, ttl_seconds, serialized)
            logger.debug(f"Cache SET: {key} (TTL: {ttl_seconds}s)")
            return True

        except (RedisError, TypeError, json.JSONEncodeError) as e:
            logger.warning(f"Redis set error for key '{key}': {e}")
            return False

    async def delete(self, key: str) -> bool:
        """Delete value from cache.

        Args:
            key: Cache key

        Returns:
            True if deleted, False otherwise
        """
        if not self._connected or not self._client:
            return False

        try:
            deleted = await self._client.delete(key)
            if deleted:
                logger.debug(f"Cache DELETE: {key}")
            return bool(deleted)
        except RedisError as e:
            logger.warning(f"Redis delete error for key '{key}': {e}")
            return False

    async def delete_pattern(self, pattern: str) -> int:
        """Delete all keys matching a pattern.

        Args:
            pattern: Redis key pattern (e.g., "weather:*")

        Returns:
            Number of keys deleted
        """
        if not self._connected or not self._client:
            return 0

        try:
            keys = []
            async for key in self._client.scan_iter(match=pattern):
                keys.append(key)

            if keys:
                deleted = await self._client.delete(*keys)
                logger.info(f"Cache DELETE pattern '{pattern}': {deleted} keys")
                return deleted
            return 0

        except RedisError as e:
            logger.warning(f"Redis delete pattern error for '{pattern}': {e}")
            return 0

    async def clear(self) -> bool:
        """Clear all cache entries.

        Returns:
            True if successful, False otherwise
        """
        if not self._connected or not self._client:
            return False

        try:
            await self._client.flushdb()
            logger.warning("Cache CLEARED - all entries deleted")
            return True
        except RedisError as e:
            logger.error(f"Redis flush error: {e}")
            return False

    async def get_stats(self) -> dict:
        """Get cache statistics.

        Returns:
            Dict with cache stats
        """
        if not self._connected or not self._client:
            return {
                "connected": False,
                "error": "Not connected to Redis",
            }

        try:
            info = await self._client.info()
            return {
                "connected": True,
                "used_memory_human": info.get("used_memory_human"),
                "total_keys": await self._client.dbsize(),
                "hits": info.get("keyspace_hits", 0),
                "misses": info.get("keyspace_misses", 0),
                "hit_rate": self._calculate_hit_rate(
                    info.get("keyspace_hits", 0),
                    info.get("keyspace_misses", 0),
                ),
            }
        except RedisError as e:
            logger.error(f"Redis stats error: {e}")
            return {
                "connected": True,
                "error": str(e),
            }

    def _calculate_hit_rate(self, hits: int, misses: int) -> float:
        """Calculate cache hit rate percentage.

        Args:
            hits: Number of cache hits
            misses: Number of cache misses

        Returns:
            Hit rate as percentage (0-100)
        """
        total = hits + misses
        if total == 0:
            return 0.0
        return round((hits / total) * 100, 2)


def cache_key(*args, **kwargs) -> str:
    """Generate a cache key from function arguments.

    Args:
        *args: Positional arguments
        **kwargs: Keyword arguments

    Returns:
        SHA256 hash of arguments as cache key
    """
    # Create a stable string representation
    key_parts = [str(arg) for arg in args]
    key_parts.extend(f"{k}={v}" for k, v in sorted(kwargs.items()))
    key_str = ":".join(key_parts)

    # Hash for consistent length
    return hashlib.sha256(key_str.encode()).hexdigest()[:32]


def cached(
    ttl: int | None = None,
    key_prefix: str = "",
    key_func: Callable | None = None,
):
    """Decorator to cache function results in Redis.

    Args:
        ttl: Time-to-live in seconds (default: from settings)
        key_prefix: Prefix for cache key (e.g., "weather")
        key_func: Custom function to generate cache key from args/kwargs

    Example:
        @cached(ttl=600, key_prefix="weather")
        async def get_weather(lat, lon):
            # This will be cached for 10 minutes
            return await weather_api.get(lat, lon)

        @cached(ttl=300, key_prefix="route", key_func=lambda origin, dest: f"{origin}-{dest}")
        async def get_route(origin, destination):
            # Custom key generation
            return await calculate_route(origin, destination)
    """

    def decorator(func: Callable):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            # Generate cache key
            if key_func:
                try:
                    key_suffix = key_func(*args, **kwargs)
                except Exception as e:
                    logger.warning(f"Custom key_func failed: {e}, using default")
                    key_suffix = cache_key(*args, **kwargs)
            else:
                key_suffix = cache_key(*args, **kwargs)

            full_key = f"{key_prefix}:{key_suffix}" if key_prefix else key_suffix

            # Try to get from cache
            cached_value = await cache_service.get(full_key)
            if cached_value is not None:
                return cached_value

            # Call function and cache result
            result = await func(*args, **kwargs)

            # Only cache if result is not None
            if result is not None:
                await cache_service.set(full_key, result, ttl=ttl)

            return result

        return wrapper

    return decorator


# Global cache service instance
cache_service = CacheService()
