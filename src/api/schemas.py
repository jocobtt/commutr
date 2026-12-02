"""Pydantic schemas for API request and response models."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class UserPreferences(BaseModel):
    """User preferences for route calculation."""

    avoid_buses: bool = False
    prefer_bike: bool = False
    avoid_metro: bool = False
    max_walk_distance_miles: float = Field(default=0.5, ge=0, le=5.0)
    max_bike_distance_miles: float = Field(default=10.0, ge=0, le=50.0)
    slack_minutes: float | None = Field(
        default=None, ge=0, description="Spare minutes before the latest acceptable arrival"
    )
    max_commute_minutes: float | None = Field(default=None, gt=0, le=300)
    bike_bonus_minutes: float = Field(
        default=0.0,
        ge=-120,
        le=120,
        description="Minutes of benefit for riding today (training plan)",
    )


class RouteRequest(BaseModel):
    """Request model for route calculation."""

    origin: str = Field(..., description="Starting address or coordinates")
    destination: str = Field(..., description="Destination address or coordinates")
    departure_time: datetime | None = Field(
        default=None, description="Departure time (defaults to now)"
    )
    preferences: UserPreferences | None = Field(
        default_factory=UserPreferences, description="User routing preferences"
    )


class RouteSegment(BaseModel):
    """A single segment of a route (walk, bike, metro, bus, drive)."""

    mode: str = Field(..., description="Transportation mode")
    duration_minutes: int = Field(..., description="Duration in minutes")
    distance_miles: float | None = Field(None, description="Distance in miles")
    instructions: str = Field(..., description="Human-readable instructions")

    # Metro/Bus specific fields
    line: str | None = Field(None, description="Transit line name")
    from_station: str | None = Field(None, description="Starting station/stop")
    to_station: str | None = Field(None, description="Ending station/stop")
    next_train_minutes: int | None = Field(None, description="Minutes until next vehicle")

    # Additional details
    details: dict | None = Field(None, description="Additional mode-specific details")


class Route(BaseModel):
    """A complete route with multiple segments."""

    id: str = Field(..., description="Unique route identifier")
    duration_minutes: int = Field(..., description="Total duration in minutes")
    segments: list[RouteSegment] = Field(..., description="Route segments")
    weather_impact: str | None = Field(None, description="Weather impact description")
    score: int = Field(..., ge=0, le=100, description="Route quality score (0-100)")
    arrival_time: datetime = Field(..., description="Estimated arrival time")
    distance_miles: float | None = Field(None, description="Total distance in miles")


class RankedOption(BaseModel):
    """One candidate the scoring model considered."""

    mode: str
    minutes: float
    cost_usd: float
    probability: float = Field(..., ge=0, le=1, description="Model probability of choosing it")
    feasible: bool
    reason: str = Field("", description="Why it was excluded, if it was")


class DecisionSummary(BaseModel):
    """Why the recommended route was chosen (present when the scoring engine decided)."""

    decision_id: str | None = Field(None, description="Use to record what you actually did")
    chosen: str
    confidence: float = Field(..., ge=0, le=1)
    explanation: str
    ranked: list[RankedOption]


class ActualChoice(BaseModel):
    """What was actually done, to improve future recommendations."""

    mode: Literal["metro", "drive", "bike", "bike_metro"]


class RoutesResponse(BaseModel):
    """Response model for route calculation."""

    routes: list[Route] = Field(..., description="List of route options")
    generated_at: datetime = Field(
        default_factory=datetime.now, description="When routes were calculated"
    )
    origin: str = Field(..., description="Origin address")
    destination: str = Field(..., description="Destination address")
    method: str | None = Field(None, description="Which engine decided: scored, agentic_llm, ...")
    decision: DecisionSummary | None = Field(None, description="Scoring breakdown, if scored")


class SystemStatus(BaseModel):
    """System health and data freshness status."""

    status: str = Field(..., description="Overall system status")
    wmata_status: str = Field(..., description="WMATA API connection status")
    weather_status: str = Field(..., description="Weather API connection status")
    maps_status: str = Field(..., description="Maps API connection status")
    last_data_update: datetime | None = Field(None, description="Last time data was refreshed")
    version: str = Field(..., description="Application version")


class Disruption(BaseModel):
    """Transit service disruption or alert."""

    id: str = Field(..., description="Alert identifier")
    type: str = Field(..., description="Disruption type (delay, closure, etc.)")
    severity: str = Field(..., description="Severity level")
    title: str = Field(..., description="Alert title")
    description: str = Field(..., description="Detailed description")
    affected_lines: list[str] = Field(default_factory=list, description="Affected transit lines")
    start_time: datetime | None = Field(None, description="When disruption started")
    end_time: datetime | None = Field(None, description="Expected end time")


class DisruptionsResponse(BaseModel):
    """Response model for service disruptions."""

    disruptions: list[Disruption] = Field(..., description="List of current disruptions")
    generated_at: datetime = Field(
        default_factory=datetime.now, description="When this data was generated"
    )
