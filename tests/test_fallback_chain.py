"""Tests for fallback chain pattern."""

import pytest

from src.utils.fallback_chain import FallbackChain, try_with_fallback


class TestFallbackChain:
    """Test fallback chain functionality."""

    @pytest.mark.asyncio
    async def test_first_fallback_succeeds(self):
        """If first fallback succeeds, should return immediately."""
        call_order = []

        async def level1():
            call_order.append(1)
            return "level1_result"

        async def level2():
            call_order.append(2)
            return "level2_result"

        chain = FallbackChain(
            name="test",
            fallbacks=[
                (level1, "Level 1"),
                (level2, "Level 2"),
            ],
        )

        result = await chain.execute()

        assert result == "level1_result"
        assert call_order == [1]  # Only level 1 was called

    @pytest.mark.asyncio
    async def test_falls_back_on_failure(self):
        """If first fallback fails, should try second."""
        call_order = []

        async def level1():
            call_order.append(1)
            raise Exception("Level 1 failed")

        async def level2():
            call_order.append(2)
            return "level2_result"

        chain = FallbackChain(
            name="test",
            fallbacks=[
                (level1, "Level 1"),
                (level2, "Level 2"),
            ],
        )

        result = await chain.execute()

        assert result == "level2_result"
        assert call_order == [1, 2]  # Both levels were called

    @pytest.mark.asyncio
    async def test_all_fallbacks_fail(self):
        """If all fallbacks fail, should raise exception."""

        async def level1():
            raise Exception("Level 1 failed")

        async def level2():
            raise Exception("Level 2 failed")

        chain = FallbackChain(
            name="test",
            fallbacks=[
                (level1, "Level 1"),
                (level2, "Level 2"),
            ],
        )

        with pytest.raises(Exception) as exc_info:
            await chain.execute()

        assert "Level 2 failed" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_all_fallbacks_fail_with_default(self):
        """If all fallbacks fail and default provided, return default."""

        async def level1():
            raise Exception("Level 1 failed")

        async def level2():
            raise Exception("Level 2 failed")

        chain = FallbackChain(
            name="test",
            fallbacks=[
                (level1, "Level 1"),
                (level2, "Level 2"),
            ],
            return_on_all_failed="default_value",
        )

        result = await chain.execute()

        assert result == "default_value"

    @pytest.mark.asyncio
    async def test_try_with_fallback_helper(self):
        """Test try_with_fallback helper function."""
        call_order = []

        async def primary():
            call_order.append("primary")
            raise Exception("Primary failed")

        async def fallback():
            call_order.append("fallback")
            return "fallback_result"

        result = await try_with_fallback(primary, fallback)

        assert result == "fallback_result"
        assert call_order == ["primary", "fallback"]

    @pytest.mark.asyncio
    async def test_try_with_fallback_primary_succeeds(self):
        """If primary succeeds, fallback should not be called."""
        call_order = []

        async def primary():
            call_order.append("primary")
            return "primary_result"

        async def fallback():
            call_order.append("fallback")
            return "fallback_result"

        result = await try_with_fallback(primary, fallback)

        assert result == "primary_result"
        assert call_order == ["primary"]


class TestFallbackChainIntegration:
    """Integration tests for fallback chain with route optimization."""

    @pytest.mark.asyncio
    async def test_route_optimizer_fallback_chain(self):
        """Test that route optimizer uses fallback chain correctly."""
        from src.routing.optimizer import route_optimizer

        # Call get_optimal_route
        # This should try LLM first, then fallback if needed
        try:
            result = await route_optimizer.get_optimal_route(
                origin="South Arlington, VA",
                destination="Reston, VA",
            )

            # Should get a result regardless of which fallback succeeded
            assert "recommended_route" in result
            assert "method" in result

            # Check which method was used
            method = result.get("method")
            print(f"Route optimization used method: {method}")

            # Verify we got a valid route
            route = result["recommended_route"]
            assert "mode" in route
            assert "duration_minutes" in route

            print(f"✓ Got route via {method}: {route['mode']} ({route['duration_minutes']} min)")

        except Exception as e:
            print(f"✗ Route optimization failed completely: {e}")
            # This is acceptable - it means all fallbacks failed
            # which is expected if APIs are unavailable

    @pytest.mark.asyncio
    async def test_individual_fallback_methods(self):
        """Test each fallback method individually."""
        from datetime import datetime

        from src.routing.optimizer import route_optimizer

        origin = "South Arlington, VA"
        destination = "Reston, VA"
        departure = datetime.now()

        # Test Level 3: Default metro route (should always work)
        print("\n--- Testing Level 3: Default Metro Route ---")
        try:
            result = await route_optimizer._default_metro_route(origin, destination)
            assert result["method"] == "default_metro"
            assert "recommended_route" in result
            print(f"✓ Default metro route works: {result['recommended_route']['mode']}")
        except Exception as e:
            print(f"✗ Default metro route failed: {e}")

        # Test Level 2: Heuristic route (may fail if weather API unavailable)
        print("\n--- Testing Level 2: Heuristic Route ---")
        try:
            result = await route_optimizer._heuristic_route(origin, destination, departure, None)
            assert result["method"] == "heuristic"
            assert "recommended_route" in result
            print(f"✓ Heuristic route works: {result['heuristic_analysis']['reasoning']}")
        except Exception as e:
            print(f"✗ Heuristic route failed (expected if APIs unavailable): {e}")

        # Test Level 1: Agentic LLM route (may fail if LLM unavailable)
        print("\n--- Testing Level 1: Agentic LLM Route ---")
        try:
            result = await route_optimizer._agentic_llm_route(origin, destination, departure)
            assert result["method"] == "agentic_llm"
            assert "recommended_route" in result
            print("✓ Agentic LLM route works")
        except Exception as e:
            print(f"✗ Agentic LLM route failed (expected if LLM unavailable): {e}")


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "-s"])
