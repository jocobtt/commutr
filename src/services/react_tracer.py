"""ReAct trajectory tracing and logging.

This module provides structured logging and tracing for the ReAct pattern,
making it easy to:
- Debug reasoning chains
- Analyze decision quality
- Store trajectories for learning
- Visualize thought processes

The ReAct pattern follows: Observation → Thought → Action → ... (repeat)
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)


@dataclass
class ReActStep:
    """
    A single step in the ReAct reasoning chain.

    Follows the explicit Observation → Thought → Action format.
    """

    step_number: int
    observation: str  # What the agent observed (tool results, context)
    thought: str  # What the agent thinks about it
    action: str | None  # What action to take (tool to call, or "CONCLUDE")
    action_input: dict[str, Any] = field(default_factory=dict)  # Arguments for action
    reasoning: str = ""  # Why this action makes sense
    confidence: float = 0.0  # Confidence in this step (0-1)
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(tz=ZoneInfo("America/New_York"))
    )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "step_number": self.step_number,
            "observation": self.observation,
            "thought": self.thought,
            "action": self.action,
            "action_input": self.action_input,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "timestamp": self.timestamp.isoformat(),
        }

    def __str__(self) -> str:
        """Pretty string representation."""
        return f"""
Step {self.step_number}:
  OBSERVATION: {self.observation}
  THOUGHT: {self.thought}
  ACTION: {self.action or "CONCLUDE"}
  {f"REASONING: {self.reasoning}" if self.reasoning else ""}
  CONFIDENCE: {self.confidence:.2f}
"""


@dataclass
class ReActTrajectory:
    """
    A complete ReAct reasoning trajectory.

    Stores the full sequence of Observation → Thought → Action steps
    that led to a final recommendation.
    """

    task_id: str  # Unique identifier for this task
    task_description: str  # What we're trying to solve
    steps: list[ReActStep] = field(default_factory=list)
    final_recommendation: dict[str, Any] | None = None
    reflection: dict[str, Any] | None = None
    success: bool = False
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(
        default_factory=lambda: datetime.now(tz=ZoneInfo("America/New_York"))
    )

    def add_step(
        self,
        observation: str,
        thought: str,
        action: str | None,
        action_input: dict[str, Any] | None = None,
        reasoning: str = "",
        confidence: float = 0.0,
    ) -> ReActStep:
        """Add a new step to the trajectory."""
        step = ReActStep(
            step_number=len(self.steps) + 1,
            observation=observation,
            thought=thought,
            action=action,
            action_input=action_input or {},
            reasoning=reasoning,
            confidence=confidence,
        )
        self.steps.append(step)
        return step

    def to_dict(self) -> dict[str, Any]:
        """Convert trajectory to dictionary for serialization."""
        return {
            "task_id": self.task_id,
            "task_description": self.task_description,
            "steps": [step.to_dict() for step in self.steps],
            "final_recommendation": self.final_recommendation,
            "reflection": self.reflection,
            "success": self.success,
            "error": self.error,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
            "num_steps": len(self.steps),
            "avg_confidence": (
                sum(s.confidence for s in self.steps) / len(self.steps) if self.steps else 0.0
            ),
        }

    def save(self, output_dir: str = "data/trajectories") -> Path:
        """
        Save trajectory to JSON file.

        Args:
            output_dir: Directory to save trajectories

        Returns:
            Path to saved file
        """
        # Create output directory if needed
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Generate filename with timestamp
        filename = (
            f"react_trajectory_{self.task_id}_{self.created_at.strftime('%Y%m%d_%H%M%S')}.json"
        )
        filepath = output_path / filename

        # Save to file
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

        logger.info(f"Saved ReAct trajectory to: {filepath}")
        return filepath

    def print_summary(self) -> None:
        """Print a human-readable summary of the trajectory."""
        print("=" * 70)
        print(f"ReAct Trajectory: {self.task_id}")
        print("=" * 70)
        print(f"Task: {self.task_description}")
        print(f"Steps: {len(self.steps)}")
        print(f"Success: {self.success}")
        print(
            f"Avg Confidence: {sum(s.confidence for s in self.steps) / len(self.steps) if self.steps else 0:.2f}"
        )

        for step in self.steps:
            print(step)

        if self.final_recommendation:
            print("\nFINAL RECOMMENDATION:")
            print(json.dumps(self.final_recommendation, indent=2))

        if self.reflection:
            print("\nREFLECTION:")
            print(json.dumps(self.reflection, indent=2))

        if self.error:
            print(f"\nERROR: {self.error}")

        print("=" * 70)


class ReActTracer:
    """
    Tracer for ReAct pattern execution.

    Provides utilities for:
    - Creating and managing trajectories
    - Logging structured ReAct steps
    - Saving trajectories for analysis
    - Generating visualizations
    """

    def __init__(self, auto_save: bool = True, output_dir: str = "data/trajectories"):
        """
        Initialize ReAct tracer.

        Args:
            auto_save: Automatically save trajectories when completed
            output_dir: Directory to save trajectories
        """
        self.auto_save = auto_save
        self.output_dir = output_dir
        self.current_trajectory: ReActTrajectory | None = None

    def start_trajectory(self, task_id: str, task_description: str, **metadata) -> ReActTrajectory:
        """
        Start a new ReAct trajectory.

        Args:
            task_id: Unique identifier for this task
            task_description: Description of what we're solving
            **metadata: Additional metadata to store

        Returns:
            New ReActTrajectory object
        """
        self.current_trajectory = ReActTrajectory(
            task_id=task_id,
            task_description=task_description,
            metadata=metadata,
        )
        logger.info(f"Started ReAct trajectory: {task_id}")
        return self.current_trajectory

    def log_step(
        self,
        observation: str,
        thought: str,
        action: str | None,
        action_input: dict[str, Any] | None = None,
        reasoning: str = "",
        confidence: float = 0.0,
    ) -> ReActStep:
        """
        Log a single ReAct step.

        Args:
            observation: What was observed
            thought: What the agent thinks
            action: What action to take (or None if concluding)
            action_input: Arguments for the action
            reasoning: Why this action makes sense
            confidence: Confidence in this step (0-1)

        Returns:
            The logged ReActStep
        """
        if not self.current_trajectory:
            raise ValueError("No active trajectory. Call start_trajectory() first.")

        step = self.current_trajectory.add_step(
            observation=observation,
            thought=thought,
            action=action,
            action_input=action_input,
            reasoning=reasoning,
            confidence=confidence,
        )

        logger.debug(f"ReAct Step {step.step_number}: {thought} → {action}")
        return step

    def complete_trajectory(
        self,
        recommendation: dict[str, Any],
        reflection: dict[str, Any] | None = None,
        success: bool = True,
    ) -> Path | None:
        """
        Complete the current trajectory with final recommendation.

        Args:
            recommendation: Final recommendation
            reflection: Reflection results (if any)
            success: Whether the trajectory succeeded

        Returns:
            Path to saved file (if auto_save enabled)
        """
        if not self.current_trajectory:
            raise ValueError("No active trajectory.")

        self.current_trajectory.final_recommendation = recommendation
        self.current_trajectory.reflection = reflection
        self.current_trajectory.success = success

        logger.info(
            f"Completed ReAct trajectory: {self.current_trajectory.task_id} "
            f"({len(self.current_trajectory.steps)} steps)"
        )

        # Auto-save if enabled
        filepath = None
        if self.auto_save:
            filepath = self.current_trajectory.save(self.output_dir)

        # Clear current trajectory
        self.current_trajectory = None

        return filepath

    def fail_trajectory(self, error: str) -> Path | None:
        """
        Mark current trajectory as failed.

        Args:
            error: Error message

        Returns:
            Path to saved file (if auto_save enabled)
        """
        if not self.current_trajectory:
            raise ValueError("No active trajectory.")

        self.current_trajectory.error = error
        self.current_trajectory.success = False

        logger.error(f"ReAct trajectory failed: {error}")

        # Auto-save if enabled
        filepath = None
        if self.auto_save:
            filepath = self.current_trajectory.save(self.output_dir)

        # Clear current trajectory
        self.current_trajectory = None

        return filepath


# Global tracer instance
_global_tracer: ReActTracer | None = None


def get_tracer() -> ReActTracer:
    """Get the global ReAct tracer instance."""
    global _global_tracer
    if _global_tracer is None:
        _global_tracer = ReActTracer()
    return _global_tracer


def load_trajectory(filepath: str) -> ReActTrajectory:
    """
    Load a saved trajectory from JSON file.

    Args:
        filepath: Path to trajectory JSON file

    Returns:
        Loaded ReActTrajectory
    """
    with open(filepath) as f:
        data = json.load(f)

    # Reconstruct trajectory
    trajectory = ReActTrajectory(
        task_id=data["task_id"],
        task_description=data["task_description"],
        final_recommendation=data.get("final_recommendation"),
        reflection=data.get("reflection"),
        success=data.get("success", False),
        error=data.get("error"),
        metadata=data.get("metadata", {}),
    )

    # Reconstruct steps
    for step_data in data.get("steps", []):
        step = ReActStep(
            step_number=step_data["step_number"],
            observation=step_data["observation"],
            thought=step_data["thought"],
            action=step_data.get("action"),
            action_input=step_data.get("action_input", {}),
            reasoning=step_data.get("reasoning", ""),
            confidence=step_data.get("confidence", 0.0),
        )
        trajectory.steps.append(step)

    return trajectory


def analyze_trajectories(trajectory_dir: str = "data/trajectories") -> dict[str, Any]:
    """
    Analyze multiple trajectories to identify patterns.

    Args:
        trajectory_dir: Directory containing trajectory JSON files

    Returns:
        Analysis results
    """
    trajectory_path = Path(trajectory_dir)
    if not trajectory_path.exists():
        return {"error": "Trajectory directory not found"}

    # Load all trajectories
    trajectories = []
    for filepath in trajectory_path.glob("react_trajectory_*.json"):
        try:
            trajectory = load_trajectory(str(filepath))
            trajectories.append(trajectory)
        except Exception as e:
            logger.warning(f"Failed to load {filepath}: {e}")

    if not trajectories:
        return {"error": "No trajectories found"}

    # Analyze
    total_trajectories = len(trajectories)
    successful = sum(1 for t in trajectories if t.success)
    failed = total_trajectories - successful

    avg_steps = sum(len(t.steps) for t in trajectories) / total_trajectories
    avg_confidence = (
        sum(
            sum(s.confidence for s in t.steps) / len(t.steps) if t.steps else 0
            for t in trajectories
        )
        / total_trajectories
    )

    # Common actions
    from collections import Counter

    all_actions = [
        step.action
        for t in trajectories
        for step in t.steps
        if step.action and step.action != "CONCLUDE"
    ]
    action_counts = Counter(all_actions)

    return {
        "total_trajectories": total_trajectories,
        "successful": successful,
        "failed": failed,
        "success_rate": successful / total_trajectories if total_trajectories > 0 else 0,
        "avg_steps": avg_steps,
        "avg_confidence": avg_confidence,
        "most_common_actions": action_counts.most_common(5),
    }
