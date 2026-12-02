"""User preference models."""

from pydantic import BaseModel, Field

from src.models.route import TransportMode


class RoutePreferences(BaseModel):
    """User preferences for route calculation."""

    avoid_modes: list[TransportMode] = Field(
        default_factory=list,
        description="Transport modes to avoid",
    )
    prefer_modes: list[TransportMode] = Field(
        default_factory=list,
        description="Preferred transport modes",
    )
    max_walk_distance_miles: float = Field(
        default=1.0,
        ge=0,
        description="Maximum walking distance in miles",
    )
    max_transfers: int = Field(
        default=3,
        ge=0,
        description="Maximum number of transfers",
    )
    prefer_fastest: bool = Field(
        default=True,
        description="Optimize for fastest route",
    )
    prefer_least_transfers: bool = Field(
        default=False,
        description="Minimize transfers even if slower",
    )
