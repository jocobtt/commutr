"""Self-Consistency implementation for improved LLM reliability.

Self-Consistency is a simple yet powerful technique:
1. Run the LLM N times independently (different random seeds)
2. Collect N independent recommendations
3. Use majority vote or pick the most confident
4. Measure agreement as an uncertainty signal

This provides "wisdom of crowds" - reduces randomness and hallucination.

Key Benefits:
- More reliable recommendations (majority vote filters out outliers)
- Uncertainty quantification (low agreement = unclear situation)
- Simple to implement and understand
- Works with any LLM reasoning pattern (ReAct, ToT, etc.)

References:
- Paper: "Self-Consistency Improves Chain of Thought Reasoning in Language Models"
- https://arxiv.org/abs/2203.11171
"""

import asyncio
import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)


@dataclass
class ConsistencySample:
    """
    A single sample from the self-consistency ensemble.

    Each sample is an independent run of the LLM with the same input.
    """

    sample_id: int
    route_type: str  # The recommended route type
    reasoning: str  # Why this route was chosen
    confidence: float  # LLM's confidence (0-1)
    full_result: dict[str, Any]  # Complete result from LLM
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(tz=ZoneInfo("America/New_York"))
    )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "sample_id": self.sample_id,
            "route_type": self.route_type,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass
class SelfConsistencyResult:
    """
    Result from self-consistency ensemble.

    Contains the aggregated recommendation and all samples for analysis.
    """

    recommendation: dict[str, Any]  # Final aggregated recommendation
    samples: list[ConsistencySample]  # All individual samples
    voting_strategy: str  # Strategy used (majority, highest_confidence, etc.)
    n_samples: int  # Number of samples generated
    agreement_score: float  # Agreement level (0-1, higher = more consistent)
    vote_distribution: dict[str, int]  # Vote counts per route type
    uncertainty: str  # High/Medium/Low based on agreement
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "recommendation": self.recommendation,
            "samples": [s.to_dict() for s in self.samples],
            "voting_strategy": self.voting_strategy,
            "n_samples": self.n_samples,
            "agreement_score": self.agreement_score,
            "vote_distribution": self.vote_distribution,
            "uncertainty": self.uncertainty,
            "metadata": self.metadata,
        }


class SelfConsistency:
    """
    Self-Consistency ensemble for improved LLM reliability.

    Runs the LLM multiple times independently and aggregates results
    using various voting strategies.
    """

    def __init__(
        self,
        llm_agent,
        voting_strategy: Literal["majority", "highest_confidence", "weighted"] = "majority",
    ):
        """
        Initialize Self-Consistency ensemble.

        Args:
            llm_agent: The LLM agent to use
            voting_strategy: How to aggregate results
                - "majority": Simple majority vote
                - "highest_confidence": Pick single most confident
                - "weighted": Weight votes by confidence
        """
        self.llm_agent = llm_agent
        self.voting_strategy = voting_strategy

    async def generate_with_consistency(
        self,
        origin: str,
        destination: str,
        current_time: datetime | None = None,
        n_samples: int = 3,
        use_tree_of_thoughts: bool = False,
        **kwargs,
    ) -> SelfConsistencyResult:
        """
        Generate recommendation using self-consistency.

        Runs the LLM n_samples times independently and aggregates results.

        Args:
            origin: Starting location
            destination: Destination location
            current_time: Current time (defaults to now)
            n_samples: Number of independent samples (default: 3)
            use_tree_of_thoughts: Whether to use ToT for each sample
            **kwargs: Additional arguments to pass to LLM

        Returns:
            SelfConsistencyResult with aggregated recommendation

        Example:
            >>> sc = SelfConsistency(llm)
            >>> result = await sc.generate_with_consistency(
            ...     "South Arlington, VA",
            ...     "Reston, VA",
            ...     n_samples=5,  # Generate 5 independent recommendations
            ... )
            >>> print(result.recommendation["route_type"])  # Majority vote
            'metro'
            >>> print(result.agreement_score)  # How much agreement?
            0.8  # 80% agreement = high confidence
        """
        time = current_time or datetime.now(tz=ZoneInfo("America/New_York"))

        logger.info(f"🎯 Self-Consistency: Generating {n_samples} independent samples...")

        # Generate N independent samples in parallel
        tasks = [
            self._generate_single_sample(
                sample_id=i,
                origin=origin,
                destination=destination,
                current_time=time,
                use_tree_of_thoughts=use_tree_of_thoughts,
                **kwargs,
            )
            for i in range(n_samples)
        ]

        samples = await asyncio.gather(*tasks)

        # Filter out failed samples
        valid_samples = [s for s in samples if s is not None]

        if not valid_samples:
            logger.error("All samples failed!")
            return self._create_fallback_result(origin, destination, n_samples)

        if len(valid_samples) < n_samples:
            logger.warning(f"Only {len(valid_samples)}/{n_samples} samples succeeded")

        # Aggregate results using voting strategy
        aggregated = self._aggregate_samples(valid_samples)

        logger.info(
            f"✅ Self-Consistency complete: {aggregated.recommendation['route_type']} "
            f"(agreement: {aggregated.agreement_score:.2%})"
        )

        return aggregated

    async def _generate_single_sample(
        self,
        sample_id: int,
        origin: str,
        destination: str,
        current_time: datetime,
        use_tree_of_thoughts: bool = False,
        **kwargs,
    ) -> ConsistencySample | None:
        """
        Generate a single independent sample.

        Args:
            sample_id: Identifier for this sample
            origin: Starting location
            destination: Destination
            current_time: Current time
            use_tree_of_thoughts: Whether to use ToT
            **kwargs: Additional arguments

        Returns:
            ConsistencySample or None if failed
        """
        try:
            # Choose method based on use_tree_of_thoughts flag
            if use_tree_of_thoughts:
                result = await self.llm_agent.optimize_route_with_tree_of_thoughts(
                    origin=origin,
                    destination=destination,
                    current_time=current_time,
                    **kwargs,
                )
            else:
                result = await self.llm_agent.optimize_route(
                    origin=origin,
                    destination=destination,
                    current_time=current_time,
                    enable_tracing=False,  # Disable tracing for speed
                    **kwargs,
                )

            # Extract key information
            recommendation = result.get("recommendation", {})
            route_type = recommendation.get("route_type", "unknown")
            reasoning = recommendation.get("reasoning", "")

            # Parse confidence
            confidence_str = recommendation.get("confidence", "medium")
            confidence = self._parse_confidence(confidence_str)

            sample = ConsistencySample(
                sample_id=sample_id,
                route_type=route_type,
                reasoning=reasoning,
                confidence=confidence,
                full_result=result,
            )

            logger.debug(f"Sample {sample_id}: {route_type} (confidence: {confidence:.2f})")
            return sample

        except Exception as e:
            logger.error(f"Sample {sample_id} failed: {e}")
            return None

    def _parse_confidence(self, confidence_str: str | float) -> float:
        """
        Parse confidence string to float.

        Args:
            confidence_str: "high"/"medium"/"low" or float 0-1

        Returns:
            Confidence as float (0-1)
        """
        if isinstance(confidence_str, (int, float)):
            return float(confidence_str)

        if isinstance(confidence_str, str):
            confidence_map = {
                "high": 0.9,
                "medium": 0.6,
                "low": 0.3,
            }
            normalized = confidence_str.strip().lower()
            return confidence_map.get(normalized, 0.5)

        raise ValueError(f"Unsupported confidence type: {type(confidence_str).__name__}")

    def _aggregate_samples(self, samples: list[ConsistencySample]) -> SelfConsistencyResult:
        """
        Aggregate samples using the selected voting strategy.

        Args:
            samples: List of valid samples

        Returns:
            SelfConsistencyResult with aggregated recommendation
        """
        # Count votes
        route_votes = [s.route_type for s in samples]
        vote_counts = Counter(route_votes)

        # Apply voting strategy
        if self.voting_strategy == "majority":
            aggregated = self._majority_vote(samples, vote_counts)
        elif self.voting_strategy == "highest_confidence":
            aggregated = self._highest_confidence(samples, vote_counts)
        elif self.voting_strategy == "weighted":
            aggregated = self._weighted_vote(samples, vote_counts)
        else:
            raise ValueError(f"Unknown voting strategy: {self.voting_strategy}")

        return aggregated

    def _majority_vote(
        self, samples: list[ConsistencySample], vote_counts: Counter
    ) -> SelfConsistencyResult:
        """
        Aggregate using simple majority vote.

        The route type with the most votes wins.
        Among samples with the winning route type, pick the one with highest confidence.
        """
        # Get winner
        winner_route, winner_count = vote_counts.most_common(1)[0]

        # Among samples with winning route, pick highest confidence
        winner_samples = [s for s in samples if s.route_type == winner_route]
        best_sample = max(winner_samples, key=lambda s: s.confidence)

        # Calculate agreement score
        agreement_score = winner_count / len(samples)

        # Determine uncertainty level
        uncertainty = self._calculate_uncertainty(agreement_score)

        return SelfConsistencyResult(
            recommendation=best_sample.full_result.get("recommendation", {}),
            samples=samples,
            voting_strategy="majority",
            n_samples=len(samples),
            agreement_score=agreement_score,
            vote_distribution=dict(vote_counts),
            uncertainty=uncertainty,
            metadata={
                "winner_route": winner_route,
                "winner_count": winner_count,
                "best_sample_id": best_sample.sample_id,
                "best_sample_confidence": best_sample.confidence,
            },
        )

    def _highest_confidence(
        self, samples: list[ConsistencySample], vote_counts: Counter
    ) -> SelfConsistencyResult:
        """
        Aggregate by picking the single most confident recommendation.

        Ignores voting - just picks the sample with highest confidence.
        """
        best_sample = max(samples, key=lambda s: s.confidence)
        winner_route = best_sample.route_type
        winner_count = vote_counts[winner_route]

        agreement_score = winner_count / len(samples)
        uncertainty = self._calculate_uncertainty(agreement_score)

        return SelfConsistencyResult(
            recommendation=best_sample.full_result.get("recommendation", {}),
            samples=samples,
            voting_strategy="highest_confidence",
            n_samples=len(samples),
            agreement_score=agreement_score,
            vote_distribution=dict(vote_counts),
            uncertainty=uncertainty,
            metadata={
                "best_sample_id": best_sample.sample_id,
                "best_sample_confidence": best_sample.confidence,
                "best_sample_reasoning": best_sample.reasoning,
            },
        )

    def _weighted_vote(
        self, samples: list[ConsistencySample], vote_counts: Counter
    ) -> SelfConsistencyResult:
        """
        Aggregate using confidence-weighted voting.

        Each vote is weighted by its confidence score.
        """
        # Calculate weighted votes for each route type
        weighted_votes: dict[str, float] = {}
        for sample in samples:
            route = sample.route_type
            weighted_votes[route] = weighted_votes.get(route, 0.0) + sample.confidence

        # Find winner
        winner_route = max(weighted_votes.items(), key=lambda x: x[1])[0]
        winner_weight = weighted_votes[winner_route]
        total_weight = sum(weighted_votes.values())

        # Among samples with winning route, pick highest confidence
        winner_samples = [s for s in samples if s.route_type == winner_route]
        best_sample = max(winner_samples, key=lambda s: s.confidence)

        # Calculate agreement score (weighted)
        agreement_score = winner_weight / total_weight if total_weight > 0 else 0.0
        uncertainty = self._calculate_uncertainty(agreement_score)

        return SelfConsistencyResult(
            recommendation=best_sample.full_result.get("recommendation", {}),
            samples=samples,
            voting_strategy="weighted",
            n_samples=len(samples),
            agreement_score=agreement_score,
            vote_distribution=dict(vote_counts),
            uncertainty=uncertainty,
            metadata={
                "winner_route": winner_route,
                "winner_weight": winner_weight,
                "total_weight": total_weight,
                "weighted_votes": weighted_votes,
                "best_sample_id": best_sample.sample_id,
            },
        )

    def _calculate_uncertainty(self, agreement_score: float) -> str:
        """
        Calculate uncertainty level based on agreement score.

        Args:
            agreement_score: Agreement level (0-1)

        Returns:
            "low", "medium", or "high" uncertainty
        """
        if agreement_score >= 0.8:
            return "low"  # High agreement = low uncertainty
        if agreement_score >= 0.5:
            return "medium"
        return "high"  # Low agreement = high uncertainty

    def _create_fallback_result(
        self, origin: str, destination: str, n_samples: int
    ) -> SelfConsistencyResult:
        """Create fallback result when all samples fail."""
        logger.warning("Creating fallback result - all samples failed")

        fallback_recommendation = {
            "route_type": "metro",
            "reasoning": "Fallback recommendation - all samples failed. Metro is typically most reliable.",
            "confidence": "low",
        }

        return SelfConsistencyResult(
            recommendation=fallback_recommendation,
            samples=[],
            voting_strategy=self.voting_strategy,
            n_samples=n_samples,
            agreement_score=0.0,
            vote_distribution={},
            uncertainty="high",
            metadata={"error": "All samples failed"},
        )


async def generate_with_self_consistency(
    llm_agent,
    origin: str,
    destination: str,
    current_time: datetime | None = None,
    n_samples: int = 3,
    voting_strategy: Literal["majority", "highest_confidence", "weighted"] = "majority",
    use_tree_of_thoughts: bool = False,
    **kwargs,
) -> SelfConsistencyResult:
    """
    Convenience function for self-consistency generation.

    Args:
        llm_agent: LLM agent instance
        origin: Starting location
        destination: Destination
        current_time: Current time
        n_samples: Number of independent samples
        voting_strategy: How to aggregate ("majority", "highest_confidence", "weighted")
        use_tree_of_thoughts: Whether to use ToT for each sample
        **kwargs: Additional arguments

    Returns:
        SelfConsistencyResult

    Example:
        >>> from src.services.llm_agent import AgenticLLM
        >>> from src.services.self_consistency import generate_with_self_consistency
        >>>
        >>> llm = AgenticLLM()
        >>> result = await generate_with_self_consistency(
        ...     llm,
        ...     "South Arlington, VA",
        ...     "Reston, VA",
        ...     n_samples=5,
        ...     voting_strategy="majority",
        ... )
        >>> print(f"Recommendation: {result.recommendation['route_type']}")
        >>> print(f"Agreement: {result.agreement_score:.1%}")
        >>> print(f"Uncertainty: {result.uncertainty}")
    """
    sc = SelfConsistency(llm_agent, voting_strategy=voting_strategy)
    return await sc.generate_with_consistency(
        origin=origin,
        destination=destination,
        current_time=current_time,
        n_samples=n_samples,
        use_tree_of_thoughts=use_tree_of_thoughts,
        **kwargs,
    )
