"""SQLAlchemy database models for route history and feedback."""

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import Boolean, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base class for all database models."""


class RouteRecommendation(Base):
    """Stores route recommendations made by the LLM agent.

    This table tracks what the system recommended to the user, separate from
    what route they actually took. This allows us to measure:
    - Recommendation adherence (did they follow the suggestion?)
    - Prediction accuracy (was the time estimate correct?)
    - Learning patterns (what recommendations work best?)
    """

    __tablename__ = "route_recommendations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow, index=True)

    # Context at time of recommendation
    origin: Mapped[str] = mapped_column(String(255))
    destination: Mapped[str] = mapped_column(String(255))
    desired_arrival_time: Mapped[datetime | None] = mapped_column(default=None)

    # What was recommended
    recommended_route_type: Mapped[str] = mapped_column(
        String(50), index=True, comment="e.g., 'metro', 'bike+metro'"
    )
    predicted_duration_minutes: Mapped[int] = mapped_column(comment="LLM's predicted travel time")
    recommended_departure_time: Mapped[datetime | None] = mapped_column(default=None)
    confidence_score: Mapped[float | None] = mapped_column(
        Float, default=None, comment="LLM's confidence in recommendation (0-1)"
    )

    # Environmental context at time of recommendation
    weather_at_recommendation: Mapped[str | None] = mapped_column(
        String(100), default=None, comment="Weather condition when recommendation made"
    )
    traffic_level: Mapped[str | None] = mapped_column(
        String(50), default=None, comment="Expected traffic: light, moderate, heavy"
    )
    metro_status_json: Mapped[str | None] = mapped_column(
        Text, default=None, comment="JSON of metro delays/incidents at recommendation time"
    )

    # Alternative options presented to user
    alternative_routes_json: Mapped[str | None] = mapped_column(
        Text, default=None, comment="JSON array of alternative route options"
    )

    # Full recommendation details
    llm_reasoning: Mapped[str | None] = mapped_column(
        Text, default=None, comment="LLM's explanation for this recommendation"
    )
    route_details_json: Mapped[str] = mapped_column(
        Text, comment="Complete route details in JSON format"
    )

    # Link to actual route taken (if any)
    actual_route_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("route_history.id", ondelete="SET NULL"), index=True
    )

    # Did user follow the recommendation?
    was_followed: Mapped[bool | None] = mapped_column(
        Boolean, default=None, comment="True if user took recommended route"
    )

    # Notification sent
    notification_sent_at: Mapped[datetime | None] = mapped_column(default=None)
    notification_method: Mapped[str | None] = mapped_column(
        String(50), default=None, comment="sms, email, push"
    )

    # Relationship to actual route
    actual_route: Mapped[Optional["RouteHistory"]] = relationship(
        "RouteHistory",
        foreign_keys=[actual_route_id],
        post_update=True,
    )

    def __repr__(self) -> str:
        """String representation of recommendation."""
        return (
            f"<RouteRecommendation(id={self.id}, type={self.recommended_route_type}, "
            f"predicted={self.predicted_duration_minutes}min, followed={self.was_followed})>"
        )


class RouteHistory(Base):
    """Stores information about routes that were actually taken."""

    __tablename__ = "route_history"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    date: Mapped[datetime] = mapped_column(default=datetime.utcnow, index=True)

    # Route information
    origin: Mapped[str] = mapped_column(String(255))
    destination: Mapped[str] = mapped_column(String(255))
    route_type: Mapped[str] = mapped_column(String(50), index=True)  # e.g., "metro", "bike+metro"

    # Duration tracking
    duration_actual: Mapped[int | None] = mapped_column(
        default=None, comment="Actual duration in minutes (if tracked)"
    )
    duration_predicted: Mapped[int] = mapped_column(
        comment="Predicted duration in minutes from routing engine"
    )

    # Context information
    weather_condition: Mapped[str | None] = mapped_column(
        String(100), default=None, comment="Weather conditions during commute"
    )

    # User rating (1-5 scale)
    user_rating: Mapped[int | None] = mapped_column(
        default=None, comment="User satisfaction rating (1-5)"
    )

    # Additional metadata
    departure_time: Mapped[datetime | None] = mapped_column(default=None)
    arrival_time: Mapped[datetime | None] = mapped_column(default=None)
    route_details_json: Mapped[str | None] = mapped_column(
        Text, default=None, comment="JSON serialized route details"
    )

    # Link to recommendation (if this route was based on a recommendation)
    recommendation_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("route_recommendations.id", ondelete="SET NULL"),
        index=True,
        comment="Link to the recommendation that suggested this route",
    )

    # Prediction accuracy tracking
    prediction_error_minutes: Mapped[int | None] = mapped_column(
        Integer,
        default=None,
        comment="Actual - Predicted duration (positive = slower than predicted)",
    )

    # Traffic/congestion data
    traffic_encountered: Mapped[str | None] = mapped_column(
        String(50),
        default=None,
        comment="Traffic level encountered: none, light, moderate, heavy",
    )

    # Specific delays by mode
    metro_delay_minutes: Mapped[int | None] = mapped_column(
        Integer, default=None, comment="Minutes of metro-specific delays"
    )
    bus_delay_minutes: Mapped[int | None] = mapped_column(
        Integer, default=None, comment="Minutes of bus-specific delays"
    )

    # Segment timing breakdown
    segment_timings_json: Mapped[str | None] = mapped_column(
        Text,
        default=None,
        comment="JSON: time breakdown per segment (bike, walk, metro, etc.)",
    )

    # Tracking method used
    tracking_method: Mapped[str | None] = mapped_column(
        String(50),
        default=None,
        comment="How was this tracked: manual, sms_confirmation, gps_auto",
    )

    # Relationships
    feedback: Mapped[list["RouteFeedback"]] = relationship(
        "RouteFeedback", back_populates="route", cascade="all, delete-orphan"
    )

    recommendation: Mapped[Optional["RouteRecommendation"]] = relationship(
        "RouteRecommendation",
        foreign_keys=[recommendation_id],
    )

    def __repr__(self) -> str:
        """String representation of route history entry."""
        return (
            f"<RouteHistory(id={self.id}, date={self.date}, "
            f"route_type={self.route_type}, rating={self.user_rating})>"
        )


class RouteFeedback(Base):
    """Stores optional user feedback about specific routes.

    This is for actionable, specific issues, not general opinions.
    Focus on quantifiable or specific problems that can inform future decisions.
    """

    __tablename__ = "route_feedback"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    route_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("route_history.id", ondelete="CASCADE"), index=True
    )

    # Specific delay cause (actionable)
    delay_cause: Mapped[str | None] = mapped_column(
        String(100),
        default=None,
        comment="Specific cause: metro_signal_issue, heavy_traffic_i66, bike_flat_tire",
    )

    # Would repeat? (simple preference signal)
    would_repeat: Mapped[bool | None] = mapped_column(
        Boolean,
        default=None,
        comment="Would you take this exact route again? True/False",
    )

    # Legacy qualitative feedback (keeping for backward compatibility)
    feedback_type: Mapped[str | None] = mapped_column(
        String(50),
        default=None,
        comment="DEPRECATED: Use delay_cause instead. Type: too_slow, uncomfortable, etc.",
    )
    notes: Mapped[str | None] = mapped_column(
        Text, default=None, comment="Additional notes from user"
    )

    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)

    # Relationship to route
    route: Mapped["RouteHistory"] = relationship("RouteHistory", back_populates="feedback")

    def __repr__(self) -> str:
        """String representation of feedback entry."""
        return (
            f"<RouteFeedback(id={self.id}, route_id={self.route_id}, "
            f"delay_cause={self.delay_cause}, would_repeat={self.would_repeat})>"
        )
