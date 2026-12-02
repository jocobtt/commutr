"""Tree of Thoughts (ToT) implementation for route optimization.

This module implements the Tree of Thoughts pattern where the LLM explores
multiple reasoning paths simultaneously, like a chess engine considering
different move sequences.

Key Concepts:
- **Thought**: A reasoning step or decision point
- **Path**: A sequence of thoughts leading to a conclusion
- **Branch**: Exploring alternative thoughts at a decision point
- **Score**: Evaluation of how promising a path is
- **Pruning**: Discarding low-scoring paths to avoid exponential explosion

For route planning, ToT explores different priorities:
- Path A: "Prioritize speed" → check traffic → recommend drive
- Path B: "Prioritize reliability" → check metro → recommend metro
- Path C: "Prioritize safety" → check weather → recommend safest option

References:
- Paper: "Tree of Thoughts: Deliberate Problem Solving with Large Language Models"
- https://arxiv.org/abs/2305.10601
"""

import asyncio
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)


@dataclass
class Thought:
    """
    A single thought in the reasoning tree.

    Represents one step in the reasoning process, like:
    "I should check if it's raining before recommending bike"
    """

    content: str  # The reasoning text
    priority: str  # What this path prioritizes (speed, reliability, safety, etc.)
    next_action: str | None = None  # Tool to call next (if any)
    reasoning: str = ""  # Why this thought makes sense
    score: float = 0.0  # How promising this thought is (0-1)
    confidence: float = 0.0  # LLM's confidence in this thought (0-1)


@dataclass
class ThoughtPath:
    """
    A complete path through the thought tree.

    Represents a sequence of thoughts leading to a recommendation.
    Example: [Check weather] → [Rain detected] → [Recommend metro]
    """

    path_id: str  # Unique identifier
    thoughts: list[Thought] = field(default_factory=list)
    tool_results: dict[str, Any] = field(default_factory=dict)
    final_recommendation: dict[str, Any] | None = None
    total_score: float = 0.0  # Cumulative score
    status: str = "exploring"  # exploring, completed, pruned, failed


class TreeOfThoughts:
    """
    Tree of Thoughts explorer for route optimization.

    This class manages the exploration of multiple reasoning paths
    to find the best route recommendation.
    """

    def __init__(
        self,
        llm_agent,
        max_paths: int = 3,
        max_depth: int = 4,
        beam_width: int = 2,
        min_score_threshold: float = 0.3,
    ):
        """
        Initialize Tree of Thoughts explorer.

        Args:
            llm_agent: The LLM agent to use for reasoning
            max_paths: Maximum number of initial paths to explore
            max_depth: Maximum depth of each path (thinking steps)
            beam_width: How many paths to keep at each level (beam search)
            min_score_threshold: Minimum score to continue exploring a path
        """
        self.llm_agent = llm_agent
        self.max_paths = max_paths
        self.max_depth = max_depth
        self.beam_width = beam_width
        self.min_score_threshold = min_score_threshold

    async def explore(
        self,
        origin: str,
        destination: str,
        current_time: datetime | None = None,
    ) -> dict[str, Any]:
        """
        Explore multiple reasoning paths and return the best recommendation.

        This is the main entry point for Tree of Thoughts exploration.

        Args:
            origin: Starting location
            destination: Destination location
            current_time: Current time (defaults to now)

        Returns:
            Dict with best recommendation and exploration metadata
        """
        time = current_time or datetime.now(tz=ZoneInfo("America/New_York"))

        logger.info(f"🌳 Starting Tree of Thoughts exploration: {origin} → {destination}")

        # Step 1: Generate initial thought paths
        initial_paths = await self._generate_initial_paths(origin, destination, time)
        logger.info(f"Generated {len(initial_paths)} initial reasoning paths")

        # Step 2: Explore each path in parallel
        active_paths = initial_paths
        for depth in range(self.max_depth):
            logger.info(f"🌳 Exploring depth {depth + 1}/{self.max_depth}")

            # Explore all active paths in parallel
            exploration_tasks = [
                self._explore_path_step(path, origin, destination, time) for path in active_paths
            ]
            updated_paths = await asyncio.gather(*exploration_tasks)

            # Prune: Keep only the best paths (beam search)
            active_paths = self._prune_paths(updated_paths)

            if not active_paths:
                logger.warning("All paths pruned - using best from previous depth")
                active_paths = sorted(updated_paths, key=lambda p: p.total_score, reverse=True)[
                    : self.beam_width
                ]
                break

            # Check if any paths have reached a conclusion
            completed_paths = [p for p in active_paths if p.status == "completed"]
            if completed_paths:
                logger.info(f"Found {len(completed_paths)} completed paths")
                break

        # Step 3: Select the best path
        all_paths = active_paths
        best_path = self._select_best_path(all_paths)

        if not best_path:
            logger.error("No valid paths found!")
            return self._create_fallback_response(origin, destination)

        logger.info(
            f"✅ Best path selected (score: {best_path.total_score:.2f}): {best_path.path_id}"
        )

        # Step 4: Return comprehensive result
        return {
            "recommendation": best_path.final_recommendation,
            "method": "tree_of_thoughts",
            "best_path_id": best_path.path_id,
            "total_paths_explored": len(initial_paths),
            "thoughts": [
                {
                    "content": t.content,
                    "priority": t.priority,
                    "score": t.score,
                    "confidence": t.confidence,
                }
                for t in best_path.thoughts
            ],
            "tool_results": best_path.tool_results,
            "path_score": best_path.total_score,
            "all_paths": self._summarize_all_paths(all_paths),
        }

    async def _generate_initial_paths(
        self,
        origin: str,
        destination: str,
        current_time: datetime,
    ) -> list[ThoughtPath]:
        """
        Generate initial reasoning paths with different priorities.

        This creates the root nodes of the thought tree, each representing
        a different way to approach the routing problem.

        Returns:
            List of initial ThoughtPath objects
        """
        # Define different reasoning priorities
        priorities = [
            {
                "name": "speed",
                "thought": "Prioritize getting there as fast as possible",
                "reasoning": "User may be in a hurry or running late",
                "first_action": "get_traffic_data",
            },
            {
                "name": "reliability",
                "thought": "Prioritize predictable, consistent travel time",
                "reasoning": "User values certainty over speed",
                "first_action": "get_transit_delays",
            },
            {
                "name": "safety_comfort",
                "thought": "Prioritize safe and comfortable commute",
                "reasoning": "User values personal safety and comfort",
                "first_action": "get_weather",
            },
        ]

        # Only explore max_paths priorities
        priorities = priorities[: self.max_paths]

        # Create initial paths
        initial_paths = []
        for i, priority_config in enumerate(priorities):
            path = ThoughtPath(
                path_id=f"path_{i}_{priority_config['name']}",
                thoughts=[
                    Thought(
                        content=priority_config["thought"],
                        priority=priority_config["name"],
                        next_action=priority_config["first_action"],
                        reasoning=priority_config["reasoning"],
                        score=1.0,  # All start equal
                        confidence=0.8,
                    )
                ],
                status="exploring",
            )
            initial_paths.append(path)

        return initial_paths

    async def _explore_path_step(
        self,
        path: ThoughtPath,
        origin: str,
        destination: str,
        current_time: datetime,
    ) -> ThoughtPath:
        """
        Take one exploration step along a path.

        This executes the next action, observes the result, and generates
        the next thought in the reasoning chain.

        Args:
            path: The path to explore
            origin: Starting location
            destination: Destination
            current_time: Current time

        Returns:
            Updated path with new thought and results
        """
        if path.status != "exploring":
            return path  # Don't explore completed/pruned paths

        # Get the most recent thought
        current_thought = path.thoughts[-1]

        # Execute the next action if specified
        if current_thought.next_action:
            try:
                action_result = await self._execute_action(
                    current_thought.next_action, origin, destination
                )
                path.tool_results[current_thought.next_action] = action_result
                logger.info(f"Path {path.path_id}: Executed {current_thought.next_action}")
            except Exception as e:
                logger.error(f"Path {path.path_id}: Action failed: {e}")
                path.status = "failed"
                return path

        # Generate next thought based on observations
        next_thought = await self._generate_next_thought(path, origin, destination, current_time)

        if next_thought is None:
            # Path has reached a conclusion
            path.status = "completed"
            logger.info(f"Path {path.path_id}: Reached conclusion")
        else:
            path.thoughts.append(next_thought)
            path.total_score += next_thought.score

        return path

    async def _execute_action(
        self,
        action_name: str,
        origin: str,
        destination: str,
    ) -> Any:
        """
        Execute a tool action and return the result.

        Args:
            action_name: Name of the tool to execute
            origin: Starting location (for routing tools)
            destination: Destination (for routing tools)

        Returns:
            Tool execution result
        """
        tools = self.llm_agent.tools

        if action_name not in tools:
            logger.warning(f"Unknown action: {action_name}")
            return {"error": f"Unknown action: {action_name}"}

        # Execute the tool
        tool = tools[action_name]

        # Call tool with appropriate arguments
        try:
            if action_name in ["get_weather", "get_transit_delays", "get_traffic_data"]:
                # These tools don't take arguments or use defaults
                result = await tool()
            elif action_name in ["get_bike_route", "get_driving_route", "get_walking_route"]:
                # These need origin/destination
                result = await tool(origin, destination)
            else:
                # Generic call
                result = await tool()

            return result
        except Exception as e:
            logger.error(f"Error executing {action_name}: {e}")
            return {"error": str(e)}

    async def _generate_next_thought(
        self,
        path: ThoughtPath,
        origin: str,
        destination: str,
        current_time: datetime,
    ) -> Thought | None:
        """
        Generate the next thought in the reasoning chain.

        Uses the LLM to analyze the current path and decide what to think/do next.

        Args:
            path: Current path being explored
            origin: Starting location
            destination: Destination
            current_time: Current time

        Returns:
            Next Thought object, or None if path should conclude
        """
        # Build prompt for next thought generation
        thoughts_summary = "\n".join(
            [
                f"Step {i + 1}: {t.content} (action: {t.next_action or 'none'})"
                for i, t in enumerate(path.thoughts)
            ]
        )

        tool_results_summary = json.dumps(path.tool_results, indent=2)

        prompt = f"""You are exploring a reasoning path for route optimization.

ROUTE: {origin} → {destination}
TIME: {current_time.strftime("%I:%M %p, %A")}
PRIORITY: {path.thoughts[0].priority}

REASONING SO FAR:
{thoughts_summary}

OBSERVATIONS (Tool Results):
{tool_results_summary}

Based on this reasoning path and observations, what should you think about next?

Options:
1. Continue reasoning - Identify another factor to check (return next thought + action)
2. Make recommendation - You have enough info to decide (return final recommendation)

Respond in JSON format:
{{
    "should_continue": true/false,
    "next_thought": "What to think about next" (if continuing),
    "next_action": "tool_name" (if continuing, null if ready to conclude),
    "reasoning": "Why this is the next logical step",
    "score": 0.0-1.0 (how promising this direction is),
    "confidence": 0.0-1.0,
    "final_recommendation": {{...}} (if should_continue=false)
}}"""

        try:
            # Call LLM — ToT path exploration uses the complex model
            from src.services.model_router import TaskType, get_model_for_task

            complex_model = get_model_for_task(TaskType.COMPLEX)
            url = f"{self.llm_agent.base_url}/api/generate"
            payload = {
                "model": complex_model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.5,  # Moderate creativity for exploration
                    "num_predict": 1000,
                },
                "format": "json",
            }

            import httpx

            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                result = json.loads(data.get("response", "{}"))

                # Parse response
                if not result.get("should_continue", True):
                    # Path has reached conclusion
                    path.final_recommendation = result.get("final_recommendation", {})
                    return None

                # Create next thought
                return Thought(
                    content=result.get("next_thought", "Continue exploring"),
                    priority=path.thoughts[0].priority,
                    next_action=result.get("next_action"),
                    reasoning=result.get("reasoning", ""),
                    score=result.get("score", 0.5),
                    confidence=result.get("confidence", 0.5),
                )

        except Exception as e:
            logger.error(f"Error generating next thought: {e}")
            # Return a default "conclude" signal
            return None

    def _prune_paths(self, paths: list[ThoughtPath]) -> list[ThoughtPath]:
        """
        Prune low-scoring paths using beam search.

        Keeps only the top beam_width paths to avoid exponential explosion.

        Args:
            paths: All paths to consider

        Returns:
            Pruned list of paths
        """
        # Filter out failed paths
        valid_paths = [p for p in paths if p.status != "failed"]

        # Filter out low-scoring paths
        promising_paths = [
            p
            for p in valid_paths
            if p.total_score / max(1, len(p.thoughts)) >= self.min_score_threshold
        ]

        if not promising_paths:
            logger.warning("No paths meet score threshold, keeping best ones anyway")
            promising_paths = valid_paths

        # Sort by total score and keep top beam_width
        sorted_paths = sorted(promising_paths, key=lambda p: p.total_score, reverse=True)

        kept_paths = sorted_paths[: self.beam_width]
        pruned_count = len(paths) - len(kept_paths)

        if pruned_count > 0:
            logger.info(f"Pruned {pruned_count} paths, keeping {len(kept_paths)}")

        # Mark pruned paths
        for path in sorted_paths[self.beam_width :]:
            path.status = "pruned"

        return kept_paths

    def _select_best_path(self, paths: list[ThoughtPath]) -> ThoughtPath | None:
        """
        Select the best path from all explored paths.

        Prioritizes completed paths with high scores.

        Args:
            paths: All paths to consider

        Returns:
            Best path, or None if no valid paths
        """
        if not paths:
            return None

        # Prefer completed paths
        completed = [p for p in paths if p.status == "completed"]
        if completed:
            return max(completed, key=lambda p: p.total_score)

        # Fall back to best incomplete path
        return max(paths, key=lambda p: p.total_score)

    def _summarize_all_paths(self, paths: list[ThoughtPath]) -> list[dict]:
        """Create summary of all paths for analysis."""
        return [
            {
                "path_id": p.path_id,
                "priority": p.thoughts[0].priority if p.thoughts else "unknown",
                "num_thoughts": len(p.thoughts),
                "total_score": p.total_score,
                "status": p.status,
                "final_thought": p.thoughts[-1].content if p.thoughts else None,
            }
            for p in paths
        ]

    def _create_fallback_response(self, origin: str, destination: str) -> dict[str, Any]:
        """Create fallback response if all paths fail."""
        logger.warning("Creating fallback response - all paths failed")
        return {
            "recommendation": {
                "route_type": "metro",
                "reasoning": "Default fallback - metro is typically the most reliable",
                "confidence": "low",
            },
            "method": "tree_of_thoughts_fallback",
            "error": "All reasoning paths failed",
        }
