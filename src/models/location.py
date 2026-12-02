"""Location and coordinate models."""

from pydantic import BaseModel, Field


class Coordinates(BaseModel):
    """Geographic coordinates."""

    latitude: float = Field(..., ge=-90, le=90, description="Latitude in degrees")
    longitude: float = Field(..., ge=-180, le=180, description="Longitude in degrees")


class Location(BaseModel):
    """A location with address and coordinates."""

    address: str = Field(..., description="Street address or place name")
    coordinates: Coordinates | None = Field(None, description="Optional geographic coordinates")
    place_id: str | None = Field(None, description="Optional place identifier from mapping API")

    def __str__(self) -> str:
        """String representation of location."""
        return self.address
