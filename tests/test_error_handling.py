#!/usr/bin/env python3
"""
Manual test script for circuit breaker and fallback chain patterns.

Run this script to test error handling in your application:
    python test_error_handling.py
"""

import asyncio
import sys

from src.routing.optimizer import route_optimizer
from src.utils.circuit_breaker import CircuitBreaker, get_circuit_breaker_status


async def test_circuit_breaker_basic():
    """Test basic circuit breaker functionality."""
    print("\n" + "=" * 60)
    print("TEST 1: Circuit Breaker Basic Functionality")
    print("=" * 60)

    # Create a test circuit
    cb = CircuitBreaker(name="test_demo", failure_threshold=3, timeout=5.0)

    print("\n1. Circuit starts CLOSED")
    print(f"   State: {cb.state.value}")
    print(f"   Failures: {cb.failure_count}/{cb.failure_threshold}")

    print("\n2. Recording 3 failures...")
    for i in range(3):
        cb.record_failure(Exception(f"Test error {i + 1}"))
        print(f"   Failure {i + 1} recorded - State: {cb.state.value}")

    print("\n3. Circuit is now OPEN (blocking calls)")
    print(f"   State: {cb.state.value}")

    print("\n4. Attempting to make a call (should be blocked)...")
    try:
        cb.call(lambda: "This won't execute")
        print("   ✗ Call went through (unexpected!)")
    except Exception as e:
        print(f"   ✓ Call blocked: {e}")

    print("\n5. Recording a success (simulating recovery)")
    cb.reset()  # Reset for demo purposes
    cb.record_success()
    print(f"   State after success: {cb.state.value}")
    print(f"   Failures: {cb.failure_count}")


async def test_fallback_chain():
    """Test fallback chain pattern with route optimization."""
    print("\n" + "=" * 60)
    print("TEST 2: Fallback Chain Pattern")
    print("=" * 60)

    print("\nTesting route optimization with fallback chain...")
    print("The optimizer will try:")
    print("  1. Agentic LLM route (may fail if LLM not running)")
    print("  2. Heuristic route (may fail if APIs unavailable)")
    print("  3. Default metro route (always succeeds)")

    try:
        result = await route_optimizer.get_optimal_route(
            origin="South Arlington, VA",
            destination="Reston, VA",
        )

        method = result.get("method", "unknown")
        route = result.get("recommended_route", {})

        print("\n✓ Route optimization succeeded!")
        print(f"  Method used: {method}")
        print(f"  Route type: {route.get('mode', 'N/A')}")
        print(f"  Duration: {route.get('duration_minutes', 'N/A')} minutes")

        if method == "agentic_llm":
            print("  Note: Using intelligent LLM agent (best option)")
        elif method == "heuristic":
            print("  Note: Using rule-based heuristic (LLM unavailable)")
        elif method == "default_metro":
            print("  Note: Using default fallback (all APIs unavailable)")

    except Exception as e:
        print(f"\n✗ Route optimization failed completely: {e}")
        print("  This means all 3 fallback levels failed")


async def test_circuit_breaker_status():
    """Show status of all circuit breakers in the system."""
    print("\n" + "=" * 60)
    print("TEST 3: Circuit Breaker Status")
    print("=" * 60)

    status = get_circuit_breaker_status()

    print(f"\nTotal circuits: {status['total_circuits']}")
    print(f"Open circuits: {status['open_circuits']}")

    if status["circuit_breakers"]:
        print("\nCircuit breaker details:")
        for name, cb_status in status["circuit_breakers"].items():
            print(f"\n  {name}:")
            print(f"    State: {cb_status['state']}")
            print(f"    Failures: {cb_status['failure_count']}/{cb_status['failure_threshold']}")

            if cb_status["state"] == "open":
                remaining = cb_status.get("time_remaining_seconds", 0)
                print(f"    Time until retry: {remaining:.1f}s")
    else:
        print("\nNo circuit breakers registered yet.")
        print("(They get registered when you make API calls)")


async def test_simulated_api_failures():
    """Simulate API failures to test circuit breaker."""
    print("\n" + "=" * 60)
    print("TEST 4: Simulated API Failures")
    print("=" * 60)

    print("\nSimulating repeated API failures...")
    print("This will trigger the circuit breaker protection.")

    from src.services.wmata import WMATAClient

    client = WMATAClient()

    print("\nAttempting 5 calls to invalid endpoint:")
    for i in range(5):
        try:
            await client._request("/invalid/endpoint/test")
            print(f"  Call {i + 1}: ✓ Success (unexpected)")
        except Exception as e:
            error_type = type(e).__name__
            print(f"  Call {i + 1}: ✗ Failed ({error_type})")

            # Check circuit status
            cb = CircuitBreaker.get_circuit("wmata_api")
            if cb:
                status = cb.get_status()
                if status["state"] == "open":
                    print(
                        f"    → Circuit breaker OPENED (will block for {status.get('time_remaining_seconds', 0):.0f}s)"
                    )
                    break

    await client.close()


async def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("CIRCUIT BREAKER & FALLBACK CHAIN TESTING")
    print("=" * 60)
    print("\nThis script tests the error handling patterns in Commutr:")
    print("  • Circuit breaker pattern (prevents repeated failed calls)")
    print("  • Fallback chain pattern (graceful degradation)")

    try:
        # Test 1: Basic circuit breaker functionality
        await test_circuit_breaker_basic()

        # Test 2: Fallback chain with route optimization
        await test_fallback_chain()

        # Test 3: Show circuit breaker status
        await test_circuit_breaker_status()

        # Test 4: Simulate API failures
        # Uncomment this to test circuit breaker with real API calls
        # await test_simulated_api_failures()

        print("\n" + "=" * 60)
        print("ALL TESTS COMPLETED")
        print("=" * 60)
        print("\nKey Takeaways:")
        print("  ✓ Circuit breakers protect against repeated failures")
        print("  ✓ Fallback chains provide graceful degradation")
        print("  ✓ Your app stays responsive even when APIs fail")

    except KeyboardInterrupt:
        print("\n\nTests interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n✗ Unexpected error during testing: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
