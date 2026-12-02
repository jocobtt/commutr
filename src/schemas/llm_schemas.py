"""Pydantic schemas for structured LLM outputs.

Ensures consistent, validated responses from the LLM.
"""

from datetime import datetime

from pydantic import BaseModel, Field, field_validator


class UncertaintyFactors(BaseModel):
    """Factors that create uncertainty in the recommendation."""

    factor: str = Field(..., description="What makes this uncertain")
    impact: str = Field(..., description="How this affects the recommendation (low|medium|high)")
    mitigation: str | None = Field(None, description="How to reduce this uncertainty")


class AlternativeRoute(BaseModel):
    """Alternative route if primary recommendation doesn't work."""

    route_type: str = Field(..., description="Type of route (metro|drive|bike|hybrid)")
    trigger_condition: str = Field(..., description="When to use this alternative")
    reasoning: str = Field(..., description="Why this alternative is good")


class RouteRecommendation(BaseModel):
    """Primary route recommendation from LLM."""

    route_type: str = Field(..., description="Recommended route type")
    reasoning: str = Field(..., description="Why this route is best")
    concerns: list[str] = Field(default_factory=list, description="Any concerns or caveats")
    confidence: str = Field(..., description="Confidence level (high|medium|low)")

    # Uncertainty quantification
    uncertainty_factors: list[UncertaintyFactors] = Field(
        default_factory=list, description="Factors creating uncertainty"
    )
    alternative_if_wrong: AlternativeRoute | None = Field(
        None, description="Backup route if this doesn't work"
    )

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, v):
        """Ensure confidence is one of the allowed values."""
        if v not in ["high", "medium", "low"]:
            raise ValueError("Confidence must be high, medium, or low")
        return v

    @field_validator("route_type")
    @classmethod
    def validate_route_type(cls, v):
        """Ensure route type is valid."""
        valid_types = ["metro", "drive", "bike", "hybrid", "bike_metro", "walk"]
        if v not in valid_types:
            raise ValueError(f"Route type must be one of {valid_types}")
        return v


class PlanningStep(BaseModel):
    """A single step in the LLM's planning process."""

    step_number: int = Field(..., description="Step number in sequence")
    action: str = Field(..., description="What to do in this step")
    tools_needed: list[str] = Field(default_factory=list, description="Tools to use")
    condition: str | None = Field(None, description="Condition for this step (if conditional)")
    expected_outcome: str = Field(..., description="What we expect to learn")


class MultiStepPlan(BaseModel):
    """Multi-step plan for complex routing decisions."""

    goal: str = Field(..., description="Overall goal of the plan")
    steps: list[PlanningStep] = Field(..., description="Sequential steps to execute")
    estimated_duration_seconds: int = Field(..., description="How long plan will take")


class Reflection(BaseModel):
    """LLM's reflection on its own recommendation."""

    reviewed_recommendation: str = Field(..., description="Summary of what was recommended")
    missing_factors: list[str] = Field(
        default_factory=list, description="Factors that might have been missed"
    )
    improvements: list[str] = Field(
        default_factory=list, description="How the recommendation could be improved"
    )
    confidence_after_reflection: str = Field(
        ..., description="Confidence after reflecting (high|medium|low)"
    )
    should_revise: bool = Field(..., description="Whether recommendation should be revised")
    revision_reasoning: str | None = Field(
        None, description="Why revision is needed (if should_revise=True)"
    )


class LLMResponse(BaseModel):
    """Complete structured response from LLM."""

    thinking: str = Field(..., description="LLM's reasoning process")
    plan: MultiStepPlan | None = Field(None, description="Multi-step plan (if complex)")
    tools_to_use: list[str] = Field(default_factory=list, description="Tools to call")
    recommendation: RouteRecommendation | None = Field(
        None, description="Final recommendation (after tools called)"
    )
    reflection: Reflection | None = Field(None, description="Self-reflection on recommendation")
    timestamp: datetime = Field(default_factory=datetime.now)


class ToolResult(BaseModel):
    """Result from a tool execution."""

    tool_name: str = Field(..., description="Name of tool that was called")
    success: bool = Field(..., description="Whether tool call succeeded")
    data: dict = Field(..., description="Tool return data")
    error: str | None = Field(None, description="Error message if failed")
    execution_time_ms: float = Field(..., description="How long tool took")


class AgenticLoopState(BaseModel):
    """State of the agentic loop at any point."""

    iteration: int = Field(..., description="Current iteration number")
    max_iterations: int = Field(..., description="Maximum allowed iterations")
    tools_called: list[str] = Field(default_factory=list, description="Tools called so far")
    tool_results: dict = Field(default_factory=dict, description="Results from tools")
    current_recommendation: RouteRecommendation | None = Field(
        None, description="Current recommendation"
    )
    reflection_done: bool = Field(default=False, description="Whether reflection step completed")
    final: bool = Field(default=False, description="Whether this is the final state")
