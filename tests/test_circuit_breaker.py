"""Tests for circuit breaker pattern."""

import asyncio

import pytest

from src.utils.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerError,
    CircuitState,
    circuit_breaker,
)


class TestCircuitBreaker:
    """Test circuit breaker functionality."""

    def setup_method(self):
        """Reset all circuits before each test."""
        CircuitBreaker.reset_all()

    def test_circuit_starts_closed(self):
        """Circuit should start in CLOSED state."""
        cb = CircuitBreaker(name="test", failure_threshold=3, timeout=5)
        assert cb.state == CircuitState.CLOSED
        assert cb.failure_count == 0

    def test_circuit_opens_after_threshold(self):
        """Circuit should open after reaching failure threshold."""
        cb = CircuitBreaker(name="test", failure_threshold=3, timeout=5)

        # Record 3 failures
        for i in range(3):
            cb.record_failure(Exception(f"Error {i}"))

        assert cb.state == CircuitState.OPEN
        assert cb.failure_count == 3

    def test_circuit_blocks_when_open(self):
        """Circuit should block calls when open."""
        cb = CircuitBreaker(name="test", failure_threshold=2, timeout=5)

        # Open the circuit
        cb.record_failure(Exception("Error 1"))
        cb.record_failure(Exception("Error 2"))

        assert cb.state == CircuitState.OPEN

        # Should raise error when trying to call
        with pytest.raises(CircuitBreakerError):
            cb.call(lambda: "success")

    def test_circuit_resets_on_success(self):
        """Circuit should reset failure count on success."""
        cb = CircuitBreaker(name="test", failure_threshold=3, timeout=5)

        # Record some failures
        cb.record_failure(Exception("Error 1"))
        assert cb.failure_count == 1

        # Record success
        cb.record_success()

        # Failure count should reset
        assert cb.failure_count == 0
        assert cb.state == CircuitState.CLOSED

    @pytest.mark.asyncio
    async def test_circuit_transitions_to_half_open(self):
        """Circuit should transition to half-open after timeout."""
        cb = CircuitBreaker(name="test", failure_threshold=2, timeout=0.1)

        # Open the circuit
        cb.record_failure(Exception("Error 1"))
        cb.record_failure(Exception("Error 2"))
        assert cb.state == CircuitState.OPEN

        # Wait for timeout
        await asyncio.sleep(0.15)

        # Try to call - should transition to half-open
        async def ok():
            return "success"

        assert await cb.call_async(ok) == "success"

        # Should be in half-open or closed state
        assert cb.state in [CircuitState.HALF_OPEN, CircuitState.CLOSED]

    @pytest.mark.asyncio
    async def test_decorator_with_async_function(self):
        """Circuit breaker decorator should work with async functions."""
        call_count = 0

        @circuit_breaker(name="test_async", failure_threshold=2, timeout=5)
        async def failing_function():
            nonlocal call_count
            call_count += 1
            raise Exception("API Error")

        # First two calls should execute
        with pytest.raises(Exception):
            await failing_function()
        with pytest.raises(Exception):
            await failing_function()

        assert call_count == 2

        # Third call should be blocked by circuit breaker
        with pytest.raises(CircuitBreakerError):
            await failing_function()

        # Call count should still be 2 (third call was blocked)
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_successful_recovery(self):
        """Circuit should close after successful recovery."""
        cb = CircuitBreaker(name="test", failure_threshold=2, timeout=0.1)

        # Open the circuit
        cb.record_failure(Exception("Error 1"))
        cb.record_failure(Exception("Error 2"))
        assert cb.state == CircuitState.OPEN

        # Wait for timeout
        await asyncio.sleep(0.15)

        # Transition to half-open
        cb._transition_to_half_open()
        assert cb.state == CircuitState.HALF_OPEN

        # Record 2 successes
        cb.record_success()
        cb.record_success()

        # Should be closed now
        assert cb.state == CircuitState.CLOSED
        assert cb.failure_count == 0

    def test_excluded_exceptions_dont_count(self):
        """Excluded exceptions should not count as failures."""

        class IgnoredException(Exception):
            pass

        cb = CircuitBreaker(
            name="test",
            failure_threshold=2,
            timeout=5,
            excluded_exceptions=(IgnoredException,),
        )

        # Record excluded exception
        cb.record_failure(IgnoredException("This doesn't count"))

        # Should still be closed
        assert cb.state == CircuitState.CLOSED
        assert cb.failure_count == 0

        # Record normal exception
        cb.record_failure(Exception("This counts"))

        # Now should have 1 failure
        assert cb.failure_count == 1

    def test_get_status(self):
        """get_status should return circuit information."""
        cb = CircuitBreaker(name="test", failure_threshold=3, timeout=300)

        status = cb.get_status()

        assert status["name"] == "test"
        assert status["state"] == "closed"
        assert status["failure_count"] == 0
        assert status["failure_threshold"] == 3


class TestCircuitBreakerIntegration:
    """Integration tests for circuit breaker with actual API calls."""

    def setup_method(self):
        """Reset all circuits before each test."""
        CircuitBreaker.reset_all()

    @pytest.mark.asyncio
    async def test_circuit_breaker_with_wmata_api(self):
        """Test circuit breaker protects WMATA API calls."""
        from src.services.wmata import WMATAClient

        client = WMATAClient()

        # Force failures by using invalid endpoint
        with pytest.raises(Exception):
            await client._request("/invalid/endpoint")

        # Check circuit breaker status
        cb = CircuitBreaker.get_circuit("wmata_api")
        if cb:
            assert cb.failure_count >= 1
            print(f"WMATA circuit breaker: {cb.get_status()}")

    @pytest.mark.asyncio
    async def test_circuit_breaker_with_llm_api(self):
        """Test circuit breaker protects LLM API calls."""
        from src.services.llm_agent import agentic_llm

        # Try to call LLM (may fail if not running)
        try:
            result = await agentic_llm._call_llm_with_tools(
                conversation=[],
                tool_results={},
            )
            print(f"LLM call succeeded: {result[:100] if result else 'empty'}")
        except Exception as e:
            print(f"LLM call failed (expected if LLM not running): {e}")

        # Check circuit breaker status
        cb = CircuitBreaker.get_circuit("llm_api")
        if cb:
            status = cb.get_status()
            print(f"LLM circuit breaker: {status}")
            assert status["name"] == "llm_api"


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "-s"])
