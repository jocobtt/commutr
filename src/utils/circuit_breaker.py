"""Circuit breaker pattern for graceful API failure handling.

This module provides a circuit breaker decorator that prevents repeated calls
to failing services, allowing them time to recover.

Circuit states:
- CLOSED: Normal operation, requests pass through
- OPEN: Too many failures, requests blocked immediately
- HALF_OPEN: Testing if service recovered, limited requests allowed
"""

import asyncio
import logging
import time
from collections.abc import Callable
from enum import Enum
from functools import wraps
from typing import Any

logger = logging.getLogger(__name__)


class CircuitState(Enum):
    """Circuit breaker states."""

    CLOSED = "closed"  # Normal operation
    OPEN = "open"  # Service failing, blocking calls
    HALF_OPEN = "half_open"  # Testing recovery


class CircuitBreakerError(Exception):
    """Raised when circuit breaker is open."""


class CircuitBreaker:
    """
    Circuit breaker implementation.

    Tracks failures for a specific service and opens the circuit
    (blocks requests) when failure threshold is reached.

    Args:
        name: Identifier for this circuit (e.g., "wmata_api")
        failure_threshold: Number of failures before opening circuit
        timeout: Seconds to wait before attempting recovery (half-open)
        recovery_timeout: Seconds to wait in half-open before closing
        excluded_exceptions: Exception types that don't count as failures
    """

    # Class-level storage for all circuit breakers
    from typing import ClassVar

    _circuits: ClassVar[dict[str, "CircuitBreaker"]] = {}

    def __init__(
        self,
        name: str,
        failure_threshold: int = 3,
        timeout: float = 300.0,  # 5 minutes
        recovery_timeout: float = 30.0,
        excluded_exceptions: tuple = (),
    ):
        self.name = name
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.recovery_timeout = recovery_timeout
        self.excluded_exceptions = excluded_exceptions

        # State tracking
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.last_failure_time: float | None = None
        self.opened_at: float | None = None
        self.success_count_in_half_open = 0

        # Store in class-level registry
        CircuitBreaker._circuits[name] = self

    @classmethod
    def get_circuit(cls, name: str) -> "CircuitBreaker | None":
        """Get a circuit breaker by name."""
        return cls._circuits.get(name)

    @classmethod
    def get_all_circuits(cls) -> dict[str, "CircuitBreaker"]:
        """Get all registered circuit breakers."""
        return cls._circuits.copy()

    @classmethod
    def reset_all(cls):
        """Reset all circuit breakers (useful for testing)."""
        for circuit in cls._circuits.values():
            circuit.reset()

    def reset(self):
        """Reset circuit breaker to closed state."""
        logger.info(f"Circuit breaker '{self.name}' reset")
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.last_failure_time = None
        self.opened_at = None
        self.success_count_in_half_open = 0

    def _should_attempt_reset(self) -> bool:
        """Check if enough time has passed to attempt recovery."""
        if self.state != CircuitState.OPEN:
            return False

        if self.opened_at is None:
            return False

        time_open = time.time() - self.opened_at
        return time_open >= self.timeout

    def _transition_to_half_open(self):
        """Move from OPEN to HALF_OPEN state."""
        logger.info(f"Circuit breaker '{self.name}' transitioning to HALF_OPEN")
        self.state = CircuitState.HALF_OPEN
        self.success_count_in_half_open = 0

    def _transition_to_open(self):
        """Move to OPEN state due to failures."""
        logger.warning(f"Circuit breaker '{self.name}' OPEN after {self.failure_count} failures")
        self.state = CircuitState.OPEN
        self.opened_at = time.time()

    def _transition_to_closed(self):
        """Move to CLOSED state after successful recovery."""
        logger.info(f"Circuit breaker '{self.name}' CLOSED - service recovered")
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.opened_at = None
        self.success_count_in_half_open = 0

    def record_success(self):
        """Record a successful call."""
        if self.state == CircuitState.HALF_OPEN:
            self.success_count_in_half_open += 1
            # If we get 2 successes in half-open, consider circuit healthy
            if self.success_count_in_half_open >= 2:
                self._transition_to_closed()
        elif self.state == CircuitState.CLOSED:
            # Reset failure count on success in closed state
            if self.failure_count > 0:
                logger.info(f"Circuit breaker '{self.name}' - failures reset after success")
                self.failure_count = 0

    def record_failure(self, exception: Exception):
        """Record a failed call."""
        # Don't count excluded exceptions as failures
        if isinstance(exception, self.excluded_exceptions):
            return

        self.failure_count += 1
        self.last_failure_time = time.time()

        logger.warning(
            f"Circuit breaker '{self.name}' - failure {self.failure_count}/{self.failure_threshold}: {exception}"
        )

        if self.state == CircuitState.HALF_OPEN:
            # Any failure in half-open goes back to open
            logger.warning(f"Circuit breaker '{self.name}' - failure in HALF_OPEN, reopening")
            self._transition_to_open()

        elif self.state == CircuitState.CLOSED:
            # Check if we've hit the threshold
            if self.failure_count >= self.failure_threshold:
                self._transition_to_open()

    def call(self, func: Callable, *args, **kwargs) -> Any:
        """
        Execute a function through the circuit breaker.

        Raises:
            CircuitBreakerError: If circuit is open
        """
        # Check if we should attempt reset
        if self._should_attempt_reset():
            self._transition_to_half_open()

        # Block if circuit is open
        if self.state == CircuitState.OPEN:
            time_remaining = self.timeout - (time.time() - (self.opened_at or 0))
            raise CircuitBreakerError(
                f"Circuit breaker '{self.name}' is OPEN. "
                f"Service unavailable for {time_remaining:.0f}s"
            )

        # Try the call
        try:
            result = func(*args, **kwargs)
            self.record_success()
            return result
        except Exception as e:
            self.record_failure(e)
            raise

    async def call_async(self, func: Callable, *args, **kwargs) -> Any:
        """
        Execute an async function through the circuit breaker.

        Raises:
            CircuitBreakerError: If circuit is open
        """
        # Check if we should attempt reset
        if self._should_attempt_reset():
            self._transition_to_half_open()

        # Block if circuit is open
        if self.state == CircuitState.OPEN:
            time_remaining = self.timeout - (time.time() - (self.opened_at or 0))
            raise CircuitBreakerError(
                f"Circuit breaker '{self.name}' is OPEN. "
                f"Service unavailable for {time_remaining:.0f}s"
            )

        # Try the call
        try:
            result = await func(*args, **kwargs)
            self.record_success()
            return result
        except Exception as e:
            self.record_failure(e)
            raise

    def get_status(self) -> dict[str, Any]:
        """Get current circuit breaker status."""
        status = {
            "name": self.name,
            "state": self.state.value,
            "failure_count": self.failure_count,
            "failure_threshold": self.failure_threshold,
        }

        if self.state == CircuitState.OPEN and self.opened_at:
            time_open = time.time() - self.opened_at
            time_remaining = max(0, self.timeout - time_open)
            status["opened_at"] = self.opened_at
            status["time_remaining_seconds"] = round(time_remaining, 1)

        return status


def circuit_breaker(
    name: str | None = None,
    failure_threshold: int = 3,
    timeout: float = 300.0,
    recovery_timeout: float = 30.0,
    excluded_exceptions: tuple = (),
):
    """
    Decorator that adds circuit breaker protection to a function.

    Args:
        name: Circuit breaker name (defaults to function name)
        failure_threshold: Number of failures before opening circuit
        timeout: Seconds to wait before attempting recovery
        recovery_timeout: Seconds in half-open before closing
        excluded_exceptions: Exception types that don't count as failures

    Example:
        @circuit_breaker(failure_threshold=3, timeout=300)
        async def call_external_api():
            # If this fails 3 times, circuit opens for 5 minutes
            ...
    """

    def decorator(func: Callable) -> Callable:
        circuit_name = name or f"{func.__module__}.{func.__name__}"

        # Get or create circuit breaker
        circuit = CircuitBreaker.get_circuit(circuit_name)
        if circuit is None:
            circuit = CircuitBreaker(
                name=circuit_name,
                failure_threshold=failure_threshold,
                timeout=timeout,
                recovery_timeout=recovery_timeout,
                excluded_exceptions=excluded_exceptions,
            )

        if asyncio.iscoroutinefunction(func):

            @wraps(func)
            async def async_wrapper(*args, **kwargs):
                return await circuit.call_async(func, *args, **kwargs)

            return async_wrapper

        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            return circuit.call(func, *args, **kwargs)

        return sync_wrapper

    return decorator


# Health check endpoint helper
def get_circuit_breaker_status() -> dict[str, Any]:
    """
    Get status of all circuit breakers.

    Useful for health check endpoints.

    Returns:
        Dict with status of all circuits
    """
    circuits = CircuitBreaker.get_all_circuits()

    return {
        "circuit_breakers": {name: cb.get_status() for name, cb in circuits.items()},
        "total_circuits": len(circuits),
        "open_circuits": sum(1 for cb in circuits.values() if cb.state == CircuitState.OPEN),
    }
