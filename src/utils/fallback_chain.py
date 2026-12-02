"""Fallback chain pattern for graceful degradation.

This module provides utilities for creating fallback chains where if one
approach fails, we automatically try alternatives in order.

Example:
    try:
        return await agentic_llm_route()
    except LLMError:
        return await heuristic_route()
    except Exception:
        return default_metro_route()
"""

import logging
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)


class FallbackChain:
    """
    Execute a chain of fallback functions until one succeeds.

    Each function in the chain is tried in order. If one fails,
    the next is attempted. Logs which fallback was used.

    Args:
        name: Name for this fallback chain (for logging)
        fallbacks: List of (function, description) tuples to try in order
        return_on_all_failed: Value to return if all fallbacks fail
    """

    def __init__(
        self,
        name: str,
        fallbacks: list[tuple[Callable, str]],
        return_on_all_failed: Any = None,
    ):
        self.name = name
        self.fallbacks = fallbacks
        self.return_on_all_failed = return_on_all_failed

    async def execute(self, *args, **kwargs) -> Any:
        """
        Execute the fallback chain.

        Tries each fallback in order until one succeeds.

        Returns:
            Result from the first successful fallback

        Raises:
            Exception: If all fallbacks fail and return_on_all_failed is None
        """
        last_exception = None

        for i, (func, description) in enumerate(self.fallbacks):
            try:
                logger.info(
                    f"Fallback chain '{self.name}' - attempting level {i + 1}/{len(self.fallbacks)}: {description}"
                )

                # Handle both sync and async functions
                if callable(func):
                    result = func(*args, **kwargs)
                    # Await if it's a coroutine
                    if hasattr(result, "__await__"):
                        result = await result
                else:
                    result = func

                logger.info(
                    f"Fallback chain '{self.name}' - SUCCESS at level {i + 1}: {description}"
                )
                return result

            except Exception as e:
                logger.warning(
                    f"Fallback chain '{self.name}' - FAILED at level {i + 1} ({description}): {e}"
                )
                last_exception = e
                continue

        # All fallbacks failed
        logger.error(
            f"Fallback chain '{self.name}' - ALL FALLBACKS FAILED ({len(self.fallbacks)} levels)"
        )

        if self.return_on_all_failed is not None:
            logger.info(f"Fallback chain '{self.name}' - returning default value")
            return self.return_on_all_failed

        # Re-raise the last exception
        if last_exception:
            raise last_exception
        raise Exception(f"Fallback chain '{self.name}' failed with no exceptions recorded")


def fallback_chain(name: str, return_on_all_failed: Any = None):
    """
    Decorator that creates a fallback chain from multiple functions.

    Usage:
        @fallback_chain("route_optimization")
        async def get_route():
            # This is fallback level 1
            return await agentic_llm_route()

        @get_route.fallback("heuristic route")
        async def get_route_heuristic():
            # This is fallback level 2
            return await heuristic_route()

        @get_route.fallback("default metro")
        def get_route_default():
            # This is fallback level 3
            return default_metro_route()

    Args:
        name: Name for this fallback chain
        return_on_all_failed: Value to return if all fallbacks fail
    """

    def decorator(primary_func: Callable) -> Callable:
        # Store fallbacks on the function object
        primary_func._fallback_chain_name = name
        primary_func._fallbacks = [(primary_func, primary_func.__name__)]
        primary_func._return_on_all_failed = return_on_all_failed

        def add_fallback(description: str):
            """Add another fallback to the chain."""

            def fallback_decorator(fallback_func: Callable) -> Callable:
                primary_func._fallbacks.append((fallback_func, description))
                return fallback_func

            return fallback_decorator

        # Add the fallback method to the primary function
        primary_func.fallback = add_fallback

        async def wrapper(*args, **kwargs):
            chain = FallbackChain(
                name=primary_func._fallback_chain_name,
                fallbacks=primary_func._fallbacks,
                return_on_all_failed=primary_func._return_on_all_failed,
            )
            return await chain.execute(*args, **kwargs)

        # Copy metadata
        wrapper.__name__ = primary_func.__name__
        wrapper.__doc__ = primary_func.__doc__
        wrapper.fallback = add_fallback
        wrapper._fallback_chain_name = name
        wrapper._fallbacks = primary_func._fallbacks
        wrapper._return_on_all_failed = return_on_all_failed

        return wrapper

    return decorator


async def try_with_fallback(
    primary: Callable,
    fallback: Callable,
    primary_name: str = "primary",
    fallback_name: str = "fallback",
    *args,
    **kwargs,
) -> Any:
    """
    Simple helper to try a primary function with a fallback.

    Args:
        primary: Primary function to try first
        fallback: Fallback function if primary fails
        primary_name: Name for logging
        fallback_name: Name for logging
        *args, **kwargs: Arguments to pass to both functions

    Returns:
        Result from primary or fallback

    Example:
        result = await try_with_fallback(
            agentic_route,
            heuristic_route,
            origin="Arlington",
            destination="Reston"
        )
    """
    try:
        logger.info(f"Trying {primary_name}")
        result = primary(*args, **kwargs)
        if hasattr(result, "__await__"):
            result = await result
        logger.info(f"{primary_name} succeeded")
        return result
    except Exception as e:
        logger.warning(f"{primary_name} failed: {e}. Trying {fallback_name}")
        try:
            result = fallback(*args, **kwargs)
            if hasattr(result, "__await__"):
                result = await result
            logger.info(f"{fallback_name} succeeded")
            return result
        except Exception as e2:
            logger.error(f"{fallback_name} also failed: {e2}")
            raise


class FallbackRegistry:
    """
    Registry for tracking fallback usage across the application.

    Useful for monitoring which fallbacks are being triggered.
    """

    from typing import ClassVar

    _fallback_stats: ClassVar[dict[str, dict[str, Any]]] = {}

    @classmethod
    def record_fallback(cls, chain_name: str, level: int, success: bool):
        """Record that a fallback was used."""
        if chain_name not in cls._fallback_stats:
            cls._fallback_stats[chain_name] = {
                "total_attempts": 0,
                "by_level": {},
            }

        stats = cls._fallback_stats[chain_name]
        stats["total_attempts"] += 1

        if level not in stats["by_level"]:
            stats["by_level"][level] = {"attempts": 0, "successes": 0}

        stats["by_level"][level]["attempts"] += 1
        if success:
            stats["by_level"][level]["successes"] += 1

    @classmethod
    def get_stats(cls) -> dict[str, Any]:
        """Get fallback usage statistics."""
        return cls._fallback_stats.copy()

    @classmethod
    def reset_stats(cls):
        """Reset all statistics."""
        cls._fallback_stats.clear()
