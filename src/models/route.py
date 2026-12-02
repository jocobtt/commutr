"""Route and segment models."""

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class TransportMode(str, Enum):
    """Available transportation modes."""

    METRO = "metro"
    BUS = "bus"
    BIKE = "bike"
    WALK = "walk"
    DRIVE = "drive"


class RouteSegment(BaseModel):
    """A single segment of a route (one mode of transport)."""

    mode: TransportMode = Field(..., description="Mode of transportation")
    duration_minutes: float = Field(..., ge=0, description="Estimated duration in minutes")
    distance_miles: float | None = Field(None, ge=0, description="Distance in miles")
    instructions: str = Field(..., description="Human-readable instructions")

    # Transit-specific fields
    line: str | None = Field(None, description="Transit line (e.g., 'Red Line', 'Route 52')")
    from_station: str | None = Field(None, description="Starting station/stop")
    to_station: str | None = Field(None, description="Ending station/stop")
    next_arrival_minutes: int | None = Field(
        None, ge=0, description="Minutes until next vehicle arrival"
    )


class Route(BaseModel):
    """A complete route from origin to destination."""

    id: str = Field(..., description="Unique route identifier")
    segments: list[RouteSegment] = Field(..., description="List of route segments")
    total_duration_minutes: float = Field(..., ge=0, description="Total travel time")
    total_distance_miles: float | None = Field(None, ge=0, description="Total distance")
    score: float = Field(..., ge=0, le=100, description="Route quality score (0-100)")
    arrival_time: datetime = Field(..., description="Estimated arrival time")
    weather_impact: str | None = Field(None, description="Weather impact description")
    alerts: list[str] = Field(default_factory=list, description="Delays or disruptions")

    @property
    def modes_used(self) -> list[TransportMode]:
        """Get list of unique transport modes used in this route."""
        return list({segment.mode for segment in self.segments})

    @property
    def is_multi_modal(self) -> bool:
        """Check if route uses multiple transport modes."""
        return len(self.modes_used) > 1

    def __str__(self) -> str:
        """String representation of route."""
        modes = " + ".join(mode.value.title() for mode in self.modes_used)
        return f"{modes} ({self.total_duration_minutes:.0f} min)"
