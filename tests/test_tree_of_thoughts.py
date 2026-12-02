"""Tests for Tree of Thoughts implementation."""

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.services.llm_agent import AgenticLLM
from src.services.tree_of_thoughts import Thought, ThoughtPath, TreeOfThoughts


@pytest.fixture
def mock_llm_agent():
    """Create a mock LLM agent for testing."""
    agent = MagicMock(spec=AgenticLLM)
    agent.base_url = "http://localhost:11434"
    agent.model = "llama2"
    agent.tools = {
        "get_weather": AsyncMock(return_value={"temperature": 65, "condition": "clear"}),
        "get_transit_delays": AsyncMock(return_value={"delays": False}),
        "get_traffic_data": AsyncMock(return_value={"congestion": "moderate"}),
        "get_bike_route": AsyncMock(return_value={"duration_minutes": 25, "distance_miles": 8}),
        "get_driving_route": AsyncMock(return_value={"duration_minutes": 30, "distance_miles": 12}),
    }
    return agent


class TestThought:
    """Test the Thought dataclass."""

    def test_thought_creation(self):
        """Test creating a Thought."""
        thought = Thought(
            content="Check if it's raining",
            priority="safety",
            next_action="get_weather",
            reasoning="Rain affects bike viability",
            score=0.8,
            confidence=0.9,
        )

        assert thought.content == "Check if it's raining"
        assert thought.priority == "safety"
        assert thought.next_action == "get_weather"
        assert thought.score == 0.8
        assert thought.confidence == 0.9

    def test_thought_defaults(self):
        """Test Thought default values."""
        thought = Thought(
            content="Basic thought",
            priority="speed",
        )

        assert thought.next_action is None
        assert thought.reasoning == ""
        assert thought.score == 0.0
        assert thought.confidence == 0.0


class TestThoughtPath:
    """Test the ThoughtPath dataclass."""

    def test_path_creation(self):
        """Test creating a ThoughtPath."""
        path = ThoughtPath(
            path_id="test_path_1",
            thoughts=[
                Thought(
                    content="First thought",
                    priority="speed",
                    score=0.8,
                )
            ],
        )

        assert path.path_id == "test_path_1"
        assert len(path.thoughts) == 1
        assert path.status == "exploring"
        assert path.total_score == 0.0

    def test_path_defaults(self):
        """Test ThoughtPath default values."""
        path = ThoughtPath(path_id="test")

        assert path.thoughts == []
        assert path.tool_results == {}
        assert path.final_recommendation is None
        assert path.total_score == 0.0
        assert path.status == "exploring"


class TestTreeOfThoughts:
    """Test the TreeOfThoughts class."""

    def test_initialization(self, mock_llm_agent):
        """Test ToT initialization."""
        tot = TreeOfThoughts(
            llm_agent=mock_llm_agent,
            max_paths=3,
            max_depth=4,
            beam_width=2,
        )

        assert tot.llm_agent == mock_llm_agent
        assert tot.max_paths == 3
        assert tot.max_depth == 4
        assert tot.beam_width == 2

    @pytest.mark.asyncio
    async def test_generate_initial_paths(self, mock_llm_agent):
        """Test generating initial reasoning paths."""
        tot = TreeOfThoughts(llm_agent=mock_llm_agent, max_paths=3)

        paths = await tot._generate_initial_paths(
            origin="Arlington",
            destination="Reston",
            current_time=datetime(2026, 1, 10, 8, 0),
        )

        assert len(paths) == 3
        assert paths[0].path_id == "path_0_speed"
        assert paths[1].path_id == "path_1_reliability"
        assert paths[2].path_id == "path_2_safety_comfort"

        # Check that each path has initial thought
        for path in paths:
            assert len(path.thoughts) == 1
            assert path.thoughts[0].next_action is not None
            assert path.status == "exploring"

    @pytest.mark.asyncio
    async def test_execute_action(self, mock_llm_agent):
        """Test executing tool actions."""
        tot = TreeOfThoughts(llm_agent=mock_llm_agent)

        # Test weather action
        result = await tot._execute_action("get_weather", "Arlington", "Reston")
        assert result == {"temperature": 65, "condition": "clear"}

        # Test route action
        result = await tot._execute_action("get_bike_route", "Arlington", "Reston")
        assert result["duration_minutes"] == 25

        # Test unknown action
        result = await tot._execute_action("unknown_action", "Arlington", "Reston")
        assert "error" in result

    @pytest.mark.asyncio
    async def test_explore_path_step_executes_action(self, mock_llm_agent):
        """Test that explore_path_step executes the next action."""
        tot = TreeOfThoughts(llm_agent=mock_llm_agent)

        path = ThoughtPath(
            path_id="test_path",
            thoughts=[
                Thought(
                    content="Check weather",
                    priority="safety",
                    next_action="get_weather",
                    score=0.8,
                )
            ],
        )

        # Mock the next thought generation to return None (conclude)
        with patch.object(tot, "_generate_next_thought", return_value=None):
            updated_path = await tot._explore_path_step(
                path, "Arlington", "Reston", datetime(2026, 1, 10, 8, 0)
            )

        # Verify action was executed
        assert "get_weather" in updated_path.tool_results
        assert updated_path.tool_results["get_weather"]["temperature"] == 65
        assert updated_path.status == "completed"

    @pytest.mark.asyncio
    async def test_explore_path_step_continues_reasoning(self, mock_llm_agent):
        """Test that explore_path_step can continue reasoning."""
        tot = TreeOfThoughts(llm_agent=mock_llm_agent)

        path = ThoughtPath(
            path_id="test_path",
            thoughts=[
                Thought(
                    content="Check weather",
                    priority="safety",
                    next_action="get_weather",
                    score=0.8,
                )
            ],
        )

        # Mock next thought generation to return another thought
        next_thought = Thought(
            content="Check transit delays",
            priority="safety",
            next_action="get_transit_delays",
            score=0.7,
        )

        with patch.object(tot, "_generate_next_thought", return_value=next_thought):
            updated_path = await tot._explore_path_step(
                path, "Arlington", "Reston", datetime(2026, 1, 10, 8, 0)
            )

        # Verify reasoning continued
        assert len(updated_path.thoughts) == 2
        assert updated_path.thoughts[1].content == "Check transit delays"
        assert updated_path.status == "exploring"
        assert updated_path.total_score > 0

    def test_prune_paths(self, mock_llm_agent):
        """Test path pruning with beam search."""
        tot = TreeOfThoughts(llm_agent=mock_llm_agent, beam_width=2)

        # Create 4 paths with different scores
        paths = [
            ThoughtPath(
                path_id=f"path_{i}",
                thoughts=[Thought(content=f"Thought {i}", priority="speed", score=score)],
                total_score=score,
            )
            for i, score in enumerate([0.9, 0.7, 0.5, 0.3])
        ]

        # Prune to beam_width=2
        kept_paths = tot._prune_paths(paths)

        assert len(kept_paths) == 2
        assert kept_paths[0].total_score == 0.9
        assert kept_paths[1].total_score == 0.7

        # Check that low-scoring paths were marked as pruned
        assert paths[2].status == "pruned"
        assert paths[3].status == "pruned"

    def test_prune_paths_filters_failed(self, mock_llm_agent):
        """Test that failed paths are filtered out."""
        tot = TreeOfThoughts(llm_agent=mock_llm_agent, beam_width=2)

        paths = [
            ThoughtPath(
                path_id="path_0",
                thoughts=[Thought(content="Good", priority="speed", score=0.8)],
                total_score=0.8,
                status="exploring",
            ),
            ThoughtPath(
                path_id="path_1",
                thoughts=[Thought(content="Failed", priority="speed", score=0.9)],
                total_score=0.9,
                status="failed",
            ),
            ThoughtPath(
                path_id="path_2",
                thoughts=[Thought(content="Also good", priority="speed", score=0.7)],
                total_score=0.7,
                status="exploring",
            ),
        ]

        kept_paths = tot._prune_paths(paths)

        # Should keep only non-failed paths
        assert len(kept_paths) == 2
        assert all(p.status != "failed" for p in kept_paths)

    def test_select_best_path_prefers_completed(self, mock_llm_agent):
        """Test that completed paths are preferred over exploring."""
        tot = TreeOfThoughts(llm_agent=mock_llm_agent)

        paths = [
            ThoughtPath(
                path_id="path_exploring",
                total_score=0.9,
                status="exploring",
            ),
            ThoughtPath(
                path_id="path_completed",
                total_score=0.7,  # Lower score but completed
                status="completed",
            ),
        ]

        best = tot._select_best_path(paths)

        # Should prefer completed path even with lower score
        assert best.path_id == "path_completed"

    def test_select_best_path_by_score(self, mock_llm_agent):
        """Test selecting best path by score when no completed paths."""
        tot = TreeOfThoughts(llm_agent=mock_llm_agent)

        paths = [
            ThoughtPath(path_id="path_0", total_score=0.5, status="exploring"),
            ThoughtPath(path_id="path_1", total_score=0.9, status="exploring"),
            ThoughtPath(path_id="path_2", total_score=0.7, status="exploring"),
        ]

        best = tot._select_best_path(paths)

        assert best.path_id == "path_1"  # Highest score

    @pytest.mark.asyncio
    async def test_full_exploration_basic(self, mock_llm_agent):
        """Test a basic full exploration."""
        tot = TreeOfThoughts(
            llm_agent=mock_llm_agent,
            max_paths=2,
            max_depth=2,
            beam_width=1,
        )

        # Mock the next thought generation to conclude immediately
        async def mock_next_thought(*args, **kwargs):
            # Return None to conclude the path
            path = args[0]
            path.final_recommendation = {
                "route_type": "metro",
                "reasoning": "Test reasoning",
                "confidence": "high",
            }

        with patch.object(tot, "_generate_next_thought", side_effect=mock_next_thought):
            result = await tot.explore(
                origin="Arlington",
                destination="Reston",
                current_time=datetime(2026, 1, 10, 8, 0),
            )

        # Verify result structure
        assert "recommendation" in result
        assert "method" in result
        assert result["method"] == "tree_of_thoughts"
        assert "best_path_id" in result
        assert "total_paths_explored" in result
        assert result["total_paths_explored"] == 2

    def test_summarize_all_paths(self, mock_llm_agent):
        """Test path summarization."""
        tot = TreeOfThoughts(llm_agent=mock_llm_agent)

        paths = [
            ThoughtPath(
                path_id="path_0",
                thoughts=[
                    Thought(content="First", priority="speed", score=0.8),
                    Thought(content="Second", priority="speed", score=0.7),
                ],
                total_score=1.5,
                status="completed",
            ),
            ThoughtPath(
                path_id="path_1",
                thoughts=[Thought(content="Solo", priority="reliability", score=0.9)],
                total_score=0.9,
                status="exploring",
            ),
        ]

        summary = tot._summarize_all_paths(paths)

        assert len(summary) == 2
        assert summary[0]["path_id"] == "path_0"
        assert summary[0]["num_thoughts"] == 2
        assert summary[0]["status"] == "completed"
        assert summary[1]["path_id"] == "path_1"
        assert summary[1]["num_thoughts"] == 1


@pytest.mark.asyncio
async def test_llm_agent_integration(mock_llm_agent):
    """Test Tree of Thoughts integration with LLM agent."""
    # This test would require a running Ollama instance or extensive mocking
    # For now, test the method exists and has correct signature

    from src.services.llm_agent import AgenticLLM

    llm = AgenticLLM()

    # Verify method exists
    assert hasattr(llm, "optimize_route_with_tree_of_thoughts")

    # Verify it's callable
    assert callable(llm.optimize_route_with_tree_of_thoughts)


# Mark slow tests for optional execution
@pytest.mark.slow
@pytest.mark.asyncio
async def test_full_integration_with_real_llm():
    """
    Full integration test with real LLM.

    Requires: Ollama running locally with a model.
    Run with: pytest -m slow
    """
    pytest.skip("Requires real LLM - run manually")

    llm = AgenticLLM()

    result = await llm.optimize_route_with_tree_of_thoughts(
        origin="South Arlington, VA",
        destination="Reston, VA",
        current_time=datetime(2026, 1, 10, 8, 0),
        max_paths=2,  # Smaller for faster testing
        max_depth=2,
    )

    # Verify structure
    assert "recommendation" in result
    assert "method" in result
    assert result["method"] == "tree_of_thoughts"
    assert "thoughts" in result
    assert "all_paths" in result
