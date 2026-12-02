"""Tests for Self-Consistency implementation."""

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.services.self_consistency import (
    ConsistencySample,
    SelfConsistency,
)


@pytest.fixture
def mock_llm_agent():
    """Create a mock LLM agent."""
    agent = MagicMock()
    agent.optimize_route = AsyncMock()
    agent.optimize_route_with_tree_of_thoughts = AsyncMock()
    return agent


@pytest.fixture
def sample_recommendations():
    """Create sample recommendations for testing."""
    return [
        {
            "recommendation": {
                "route_type": "metro",
                "reasoning": "Most reliable",
                "confidence": "high",
            }
        },
        {
            "recommendation": {
                "route_type": "metro",
                "reasoning": "Consistent timing",
                "confidence": "medium",
            }
        },
        {
            "recommendation": {
                "route_type": "drive",
                "reasoning": "Faster today",
                "confidence": "low",
            }
        },
    ]


class TestConsistencySample:
    """Test the ConsistencySample dataclass."""

    def test_sample_creation(self):
        """Test creating a ConsistencySample."""
        sample = ConsistencySample(
            sample_id=1,
            route_type="metro",
            reasoning="Test reasoning",
            confidence=0.9,
            full_result={"key": "value"},
        )

        assert sample.sample_id == 1
        assert sample.route_type == "metro"
        assert sample.confidence == 0.9

    def test_sample_to_dict(self):
        """Test converting sample to dict."""
        sample = ConsistencySample(
            sample_id=1,
            route_type="metro",
            reasoning="Test",
            confidence=0.8,
            full_result={},
        )

        d = sample.to_dict()
        assert d["sample_id"] == 1
        assert d["route_type"] == "metro"
        assert d["confidence"] == 0.8


class TestSelfConsistency:
    """Test the SelfConsistency class."""

    def test_initialization(self, mock_llm_agent):
        """Test SelfConsistency initialization."""
        sc = SelfConsistency(mock_llm_agent, voting_strategy="majority")

        assert sc.llm_agent == mock_llm_agent
        assert sc.voting_strategy == "majority"

    def test_parse_confidence_string(self, mock_llm_agent):
        """Test parsing confidence strings."""
        sc = SelfConsistency(mock_llm_agent)

        assert sc._parse_confidence("high") == 0.9
        assert sc._parse_confidence("medium") == 0.6
        assert sc._parse_confidence("low") == 0.3
        assert sc._parse_confidence(0.75) == 0.75

    def test_parse_confidence_unknown(self, mock_llm_agent):
        """Test parsing unknown confidence string."""
        sc = SelfConsistency(mock_llm_agent)
        assert sc._parse_confidence("unknown") == 0.5

    def test_calculate_uncertainty(self, mock_llm_agent):
        """Test uncertainty calculation."""
        sc = SelfConsistency(mock_llm_agent)

        assert sc._calculate_uncertainty(0.9) == "low"
        assert sc._calculate_uncertainty(0.7) == "medium"
        assert sc._calculate_uncertainty(0.3) == "high"

    @pytest.mark.asyncio
    async def test_generate_single_sample(self, mock_llm_agent):
        """Test generating a single sample."""
        mock_llm_agent.optimize_route.return_value = {
            "recommendation": {
                "route_type": "metro",
                "reasoning": "Test",
                "confidence": "high",
            }
        }

        sc = SelfConsistency(mock_llm_agent)
        sample = await sc._generate_single_sample(
            sample_id=1,
            origin="Arlington",
            destination="Reston",
            current_time=datetime(2026, 1, 10, 8, 0),
        )

        assert sample is not None
        assert sample.sample_id == 1
        assert sample.route_type == "metro"
        assert sample.confidence == 0.9  # "high" -> 0.9

    @pytest.mark.asyncio
    async def test_generate_single_sample_with_tot(self, mock_llm_agent):
        """Test generating sample with Tree of Thoughts."""
        mock_llm_agent.optimize_route_with_tree_of_thoughts.return_value = {
            "recommendation": {
                "route_type": "metro",
                "reasoning": "ToT recommendation",
                "confidence": 0.95,
            }
        }

        sc = SelfConsistency(mock_llm_agent)
        sample = await sc._generate_single_sample(
            sample_id=1,
            origin="Arlington",
            destination="Reston",
            current_time=datetime(2026, 1, 10, 8, 0),
            use_tree_of_thoughts=True,
        )

        assert sample is not None
        assert sample.route_type == "metro"
        mock_llm_agent.optimize_route_with_tree_of_thoughts.assert_called_once()

    @pytest.mark.asyncio
    async def test_generate_single_sample_failure(self, mock_llm_agent):
        """Test handling sample generation failure."""
        mock_llm_agent.optimize_route.side_effect = Exception("LLM failed")

        sc = SelfConsistency(mock_llm_agent)
        sample = await sc._generate_single_sample(
            sample_id=1,
            origin="Arlington",
            destination="Reston",
            current_time=datetime(2026, 1, 10, 8, 0),
        )

        assert sample is None  # Should return None on failure

    def test_majority_vote(self, mock_llm_agent):
        """Test majority voting aggregation."""
        from collections import Counter

        sc = SelfConsistency(mock_llm_agent, voting_strategy="majority")

        # Create samples: 2 metro, 1 drive
        samples = [
            ConsistencySample(
                sample_id=1,
                route_type="metro",
                reasoning="Reliable",
                confidence=0.8,
                full_result={"recommendation": {"route_type": "metro"}},
            ),
            ConsistencySample(
                sample_id=2,
                route_type="metro",
                reasoning="Consistent",
                confidence=0.9,
                full_result={"recommendation": {"route_type": "metro"}},
            ),
            ConsistencySample(
                sample_id=3,
                route_type="drive",
                reasoning="Fast",
                confidence=0.7,
                full_result={"recommendation": {"route_type": "drive"}},
            ),
        ]

        vote_counts = Counter([s.route_type for s in samples])
        result = sc._majority_vote(samples, vote_counts)

        assert result.recommendation["route_type"] == "metro"
        assert result.agreement_score == 2 / 3  # 2 out of 3 voted for metro
        assert result.uncertainty == "medium"  # 67% agreement
        assert result.vote_distribution == {"metro": 2, "drive": 1}

    def test_highest_confidence(self, mock_llm_agent):
        """Test highest confidence aggregation."""
        from collections import Counter

        sc = SelfConsistency(mock_llm_agent, voting_strategy="highest_confidence")

        # Create samples: drive has highest confidence despite being minority
        samples = [
            ConsistencySample(
                sample_id=1,
                route_type="metro",
                reasoning="Reliable",
                confidence=0.7,
                full_result={"recommendation": {"route_type": "metro"}},
            ),
            ConsistencySample(
                sample_id=2,
                route_type="metro",
                reasoning="Consistent",
                confidence=0.8,
                full_result={"recommendation": {"route_type": "metro"}},
            ),
            ConsistencySample(
                sample_id=3,
                route_type="drive",
                reasoning="Very confident",
                confidence=0.95,  # Highest confidence
                full_result={"recommendation": {"route_type": "drive"}},
            ),
        ]

        vote_counts = Counter([s.route_type for s in samples])
        result = sc._highest_confidence(samples, vote_counts)

        # Should pick drive despite it being minority (highest confidence)
        assert result.recommendation["route_type"] == "drive"
        assert result.metadata["best_sample_confidence"] == 0.95

    def test_weighted_vote(self, mock_llm_agent):
        """Test weighted voting aggregation."""
        from collections import Counter

        sc = SelfConsistency(mock_llm_agent, voting_strategy="weighted")

        # Metro: 0.7 + 0.8 = 1.5
        # Drive: 0.9
        # Metro should win weighted vote
        samples = [
            ConsistencySample(
                sample_id=1,
                route_type="metro",
                reasoning="Reliable",
                confidence=0.7,
                full_result={"recommendation": {"route_type": "metro"}},
            ),
            ConsistencySample(
                sample_id=2,
                route_type="metro",
                reasoning="Consistent",
                confidence=0.8,
                full_result={"recommendation": {"route_type": "metro"}},
            ),
            ConsistencySample(
                sample_id=3,
                route_type="drive",
                reasoning="Fast",
                confidence=0.9,
                full_result={"recommendation": {"route_type": "drive"}},
            ),
        ]

        vote_counts = Counter([s.route_type for s in samples])
        result = sc._weighted_vote(samples, vote_counts)

        assert result.recommendation["route_type"] == "metro"
        assert result.metadata["weighted_votes"]["metro"] == 1.5
        assert result.metadata["weighted_votes"]["drive"] == 0.9

    @pytest.mark.asyncio
    async def test_full_consistency_generation(self, mock_llm_agent):
        """Test full self-consistency generation."""
        # Mock LLM to return different results
        mock_llm_agent.optimize_route.side_effect = [
            {
                "recommendation": {
                    "route_type": "metro",
                    "reasoning": "Test 1",
                    "confidence": "high",
                }
            },
            {
                "recommendation": {
                    "route_type": "metro",
                    "reasoning": "Test 2",
                    "confidence": "medium",
                }
            },
            {
                "recommendation": {
                    "route_type": "drive",
                    "reasoning": "Test 3",
                    "confidence": "low",
                }
            },
        ]

        sc = SelfConsistency(mock_llm_agent, voting_strategy="majority")
        result = await sc.generate_with_consistency(
            origin="Arlington",
            destination="Reston",
            n_samples=3,
        )

        assert result.n_samples == 3
        assert len(result.samples) == 3
        assert result.recommendation["route_type"] == "metro"  # Majority
        assert result.agreement_score == 2 / 3  # 2 out of 3
        assert result.voting_strategy == "majority"

    @pytest.mark.asyncio
    async def test_fallback_on_all_failures(self, mock_llm_agent):
        """Test fallback when all samples fail."""
        mock_llm_agent.optimize_route.side_effect = Exception("Always fails")

        sc = SelfConsistency(mock_llm_agent)
        result = await sc.generate_with_consistency(
            origin="Arlington",
            destination="Reston",
            n_samples=3,
        )

        # Should return fallback
        assert result.recommendation["route_type"] == "metro"  # Fallback to metro
        assert result.agreement_score == 0.0
        assert result.uncertainty == "high"
        assert "error" in result.metadata


# Mark slow tests for optional execution
@pytest.mark.slow
@pytest.mark.asyncio
async def test_full_integration_with_real_llm():
    """
    Full integration test with real LLM.

    Requires: Ollama running locally.
    Run with: pytest -m slow
    """
    pytest.skip("Requires real LLM - run manually")

    from src.services.llm_agent import AgenticLLM

    llm = AgenticLLM()

    result = await llm.optimize_route_with_self_consistency(
        origin="South Arlington, VA",
        destination="Reston, VA",
        n_samples=3,
    )

    # Verify structure
    assert "recommendation" in result
    assert "agreement_score" in result
    assert "samples" in result
    assert "uncertainty" in result
