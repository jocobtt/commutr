"""Unit tests for LLM agent with mocked LLM responses.

Tests the agentic loop, tool calling, and decision making without
requiring actual LLM API calls.
"""

import json
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.services.llm_agent import AgenticLLM


def _ollama_reply(payload: dict) -> MagicMock:
    """A fake httpx response carrying an Ollama /api/generate body."""
    reply = MagicMock()
    reply.raise_for_status.return_value = None
    reply.json.return_value = {"response": json.dumps(payload)}
    return reply


class TestLLMAgentInitialization:
    """Test LLM agent initialization."""

    def test_agent_initialization(self):
        """Test agent initializes with correct settings."""
        llm = AgenticLLM()

        assert llm.provider is not None
        assert llm.model is not None
        assert llm.tools is not None
        assert isinstance(llm.tools, dict)
        assert len(llm.tools) > 0

    def test_tools_registration(self):
        """Test that all expected tools are registered."""
        llm = AgenticLLM()

        expected_tools = [
            "get_weather",
            "get_transit_delays",
            "get_route_option",
            "get_traffic_data",
            "get_silver_line_status",
            "get_next_metro_trains",
            "check_metro_delays",
            "get_bike_route",
            "get_driving_route",
            "get_walking_route",
        ]

        for tool in expected_tools:
            assert tool in llm.tools, f"Tool {tool} not registered"


class TestOptimizeRoute:
    """Test the optimize_route method."""

    @pytest.mark.asyncio
    async def test_optimize_route_basic(self, mock_llm_response):
        """Test optimize_route with mocked LLM response."""
        llm = AgenticLLM()

        # Mock the LLM call
        with patch.object(llm, "_call_llm_with_tools", return_value=json.dumps(mock_llm_response)):
            result = await llm.optimize_route(
                origin="South Arlington, VA",
                destination="Reston, VA",
                current_time=datetime(2026, 1, 10, 8, 0),
            )

        # Check result structure
        assert "recommendation" in result
        assert "tool_results" in result
        assert isinstance(result, dict)

    @pytest.mark.asyncio
    async def test_optimize_route_with_tools(self, mock_llm_response):
        """Test optimize_route calls appropriate tools."""
        llm = AgenticLLM()

        # Mock LLM to request tools, then make recommendation
        tool_request = mock_llm_response.copy()
        tool_request["tools_to_use"] = ["get_weather", "get_transit_delays"]

        final_response = mock_llm_response.copy()
        final_response["tools_to_use"] = []

        call_count = 0

        def mock_llm_call(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return json.dumps(tool_request)
            return json.dumps(final_response)

        with patch.object(llm, "_call_llm_with_tools", side_effect=mock_llm_call):
            with patch.object(llm, "get_weather", return_value={"temp": 70}):
                with patch.object(llm, "get_transit_delays", return_value={"delays": False}):
                    result = await llm.optimize_route(
                        origin="Arlington",
                        destination="Reston",
                        current_time=datetime.now(),
                    )

        # Should have called tools
        assert "tool_results" in result
        assert call_count >= 2  # At least 2 LLM calls (tool request + final)

    @pytest.mark.asyncio
    async def test_optimize_route_max_iterations(self):
        """Test optimize_route respects max_iterations."""
        llm = AgenticLLM()

        # Mock LLM to always request tools (never finish)
        tool_request = {
            "tools_to_use": ["get_weather"],
            "thinking": "Still thinking...",
        }

        call_count = 0

        def mock_llm_call(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return json.dumps(tool_request)

        with patch.object(llm, "_call_llm_with_tools", side_effect=mock_llm_call):
            with patch.object(llm, "get_weather", return_value={}):
                result = await llm.optimize_route(
                    origin="Arlington",
                    destination="Reston",
                    current_time=datetime.now(),
                )

        # Should stop at max_iterations
        assert "iterations_used" in result
        assert result["iterations_used"] <= 5  # Default max


class TestAgenticLoop:
    """Test the _agentic_loop method."""

    @pytest.mark.asyncio
    async def test_agentic_loop_single_step(self, mock_llm_response):
        """Test agentic loop completes in single step."""
        llm = AgenticLLM()

        # Mock LLM to give final answer immediately
        final_response = mock_llm_response.copy()
        final_response["tools_to_use"] = []

        with patch.object(llm, "_call_llm_with_tools", return_value=json.dumps(final_response)):
            result = await llm._agentic_loop(
                system_prompt="Test",
                user_prompt="Test",
                max_iterations=5,
            )

        assert "recommendation" in result
        assert result["iterations_used"] == 1

    @pytest.mark.asyncio
    async def test_agentic_loop_with_reflection(self, mock_llm_response):
        """Test agentic loop with reflection enabled."""
        llm = AgenticLLM()

        # Mock responses
        final_response = mock_llm_response.copy()
        final_response["tools_to_use"] = []

        reflection_response = {
            "missing_factors": [],
            "should_revise": False,
            "confidence_reassessment": "high",
        }

        call_count = 0

        def mock_llm_call(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return json.dumps(final_response)
            return json.dumps(reflection_response)

        with patch.object(llm, "_call_llm_with_tools", side_effect=mock_llm_call):
            result = await llm._agentic_loop(
                system_prompt="Test",
                user_prompt="Test",
                enable_reflection=True,
            )

        assert "reflection" in result
        assert result["with_reflection"] is True

    @pytest.mark.asyncio
    async def test_agentic_loop_invalid_json(self):
        """Test agentic loop handles invalid JSON from LLM."""
        llm = AgenticLLM()

        # Mock LLM to return invalid JSON, then valid JSON
        call_count = 0

        def mock_llm_call(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return "This is not JSON"
            return json.dumps({"tools_to_use": [], "recommendation": {"route_type": "metro"}})

        with patch.object(llm, "_call_llm_with_tools", side_effect=mock_llm_call):
            result = await llm._agentic_loop(
                system_prompt="Test",
                user_prompt="Test",
            )

        # Should have handled invalid JSON and continued
        assert "recommendation" in result


class TestReflection:
    """Test the reflection step."""

    @pytest.mark.asyncio
    async def test_reflect_on_recommendation(self, mock_llm_response):
        """Test reflection analyzes recommendation."""
        llm = AgenticLLM()

        reflection_response = {
            "missing_factors": ["traffic conditions not checked"],
            "improvements": ["Check I-66 traffic"],
            "should_revise": True,
            "confidence_after_reflection": "medium",
        }

        with patch(
            "httpx.AsyncClient.post", new=AsyncMock(return_value=_ollama_reply(reflection_response))
        ):
            result = await llm._reflect_on_recommendation(
                conversation=[],
                recommendation=mock_llm_response["recommendation"],
                tool_results={},
            )

        assert "missing_factors" in result
        assert "should_revise" in result
        assert result["should_revise"] is True

    @pytest.mark.asyncio
    async def test_reflection_error_handling(self):
        """Test reflection handles errors gracefully."""
        llm = AgenticLLM()

        # Mock LLM to raise error
        with patch("httpx.AsyncClient.post", new=AsyncMock(side_effect=Exception("API Error"))):
            result = await llm._reflect_on_recommendation(
                conversation=[],
                recommendation={"route_type": "metro"},
                tool_results={},
            )

        # Should return error dict
        assert "error" in result
        assert result["should_revise"] is False


class TestPlanning:
    """Test the planning step."""

    @pytest.mark.asyncio
    async def test_create_plan_needed(self):
        """Test plan creation when needed."""
        llm = AgenticLLM()

        plan_response = {
            "needs_plan": True,
            "plan": {
                "goal": "Find best route",
                "steps": [
                    {
                        "step_number": 1,
                        "action": "Check weather",
                        "tools_needed": ["get_weather"],
                    },
                    {
                        "step_number": 2,
                        "action": "Check metro status",
                        "tools_needed": ["get_silver_line_status"],
                    },
                ],
            },
        }

        with patch(
            "httpx.AsyncClient.post", new=AsyncMock(return_value=_ollama_reply(plan_response))
        ):
            result = await llm._create_plan(conversation=[])

        assert result is not None
        assert "goal" in result
        assert "steps" in result
        assert len(result["steps"]) == 2

    @pytest.mark.asyncio
    async def test_create_plan_not_needed(self):
        """Test plan creation when not needed."""
        llm = AgenticLLM()

        plan_response = {"needs_plan": False}

        with patch(
            "httpx.AsyncClient.post", new=AsyncMock(return_value=_ollama_reply(plan_response))
        ):
            result = await llm._create_plan(conversation=[])

        assert result is None


class TestHealthCheck:
    """Test LLM health check."""

    @pytest.mark.asyncio
    async def test_health_check_success(self):
        """Test health check when LLM is available."""
        llm = AgenticLLM()

        # Mock successful response
        with patch("httpx.AsyncClient.get") as mock_get:
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_get.return_value = mock_response

            result = await llm.health_check()

        assert result is True

    @pytest.mark.asyncio
    async def test_health_check_failure(self):
        """Test health check when LLM is unavailable."""
        llm = AgenticLLM()

        # Mock failed response
        with patch("httpx.AsyncClient.get", side_effect=Exception("Connection refused")):
            result = await llm.health_check()

        assert result is False


class TestLLMCallWithCircuitBreaker:
    """Test LLM calls with circuit breaker protection."""

    @pytest.mark.asyncio
    async def test_llm_call_success(self, mock_llm_response):
        """Test successful LLM call."""
        llm = AgenticLLM()

        mock_response = MagicMock()
        mock_response.json.return_value = {"response": json.dumps(mock_llm_response)}

        with patch("httpx.AsyncClient.post", return_value=mock_response) as mock_post:
            result = await llm._call_llm_with_tools(
                conversation=[{"role": "user", "content": "Test"}],
                tool_results={},
            )

        # Should have called API
        assert mock_post.called
        # Should return JSON string
        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_llm_call_with_circuit_breaker(self):
        """Test circuit breaker opens after failures."""
        from src.utils.circuit_breaker import CircuitBreakerError

        llm = AgenticLLM()

        # Mock 3 failures
        with patch("httpx.AsyncClient.post", side_effect=Exception("API Error")):
            # First 3 calls should fail
            for _i in range(3):
                with pytest.raises(Exception):
                    await llm._call_llm_with_tools(
                        conversation=[],
                        tool_results={},
                    )

            # 4th call should be blocked by circuit breaker
            with pytest.raises(CircuitBreakerError):
                await llm._call_llm_with_tools(
                    conversation=[],
                    tool_results={},
                )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
