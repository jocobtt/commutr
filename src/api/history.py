"""API endpoints for route history and feedback."""

import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from src.services.database import get_db
from src.services.history import RouteFeedbackRepository, RouteHistoryRepository

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/history", tags=["history"])


# =============================================================================
# Request/Response Models
# =============================================================================


class RouteHistoryCreate(BaseModel):
    """Request model for creating route history."""

    origin: str = Field(..., description="Origin address")
    destination: str = Field(..., description="Destination address")
    route_type: str = Field(..., description="Route type (e.g., 'metro', 'bike+metro')")
    duration_predicted: int = Field(..., ge=0, description="Predicted duration in minutes")
    weather_condition: str | None = Field(None, description="Weather condition")
    departure_time: datetime | None = Field(None, description="When route started")
    arrival_time: datetime | None = Field(None, description="When route ended")
    route_details_json: str | None = Field(None, description="JSON route details")


class RouteHistoryResponse(BaseModel):
    """Response model for route history."""

    id: str
    date: datetime
    origin: str
    destination: str
    route_type: str
    duration_actual: int | None
    duration_predicted: int
    weather_condition: str | None
    user_rating: int | None
    departure_time: datetime | None
    arrival_time: datetime | None

    class Config:
        from_attributes = True


class RatingUpdate(BaseModel):
    """Request model for updating route rating."""

    rating: int = Field(..., ge=1, le=5, description="Rating from 1-5")


class FeedbackCreate(BaseModel):
    """Request model for creating feedback."""

    route_id: str = Field(..., description="Route history ID")
    feedback_type: str = Field(
        ..., description="Feedback type (e.g., 'too_slow', 'good', 'uncomfortable')"
    )
    notes: str | None = Field(None, description="Additional notes")


class FeedbackResponse(BaseModel):
    """Response model for feedback."""

    id: str
    route_id: str
    feedback_type: str
    notes: str | None
    created_at: datetime

    class Config:
        from_attributes = True


# =============================================================================
# Route History Endpoints
# =============================================================================


@router.post("/routes", response_model=RouteHistoryResponse, status_code=status.HTTP_201_CREATED)
async def create_route_history(
    route_data: RouteHistoryCreate,
    db: AsyncSession = Depends(get_db),
) -> RouteHistoryResponse:
    """Create a new route history record.

    This endpoint is called when a user takes a route to track it in the database.
    """
    try:
        # Import here to avoid circular dependency
        from src.models.database import RouteHistory

        history = RouteHistory(
            origin=route_data.origin,
            destination=route_data.destination,
            route_type=route_data.route_type,
            duration_predicted=route_data.duration_predicted,
            weather_condition=route_data.weather_condition,
            departure_time=route_data.departure_time,
            arrival_time=route_data.arrival_time,
            route_details_json=route_data.route_details_json,
        )

        # Calculate actual duration if both times provided
        if route_data.departure_time and route_data.arrival_time:
            actual_duration = (
                route_data.arrival_time - route_data.departure_time
            ).total_seconds() / 60
            history.duration_actual = int(actual_duration)

        db.add(history)
        await db.flush()

        logger.info(f"Created route history: {history.id}")
        return RouteHistoryResponse.model_validate(history)

    except Exception as e:
        logger.error(f"Error creating route history: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create route history",
        ) from e


@router.get("/routes", response_model=list[RouteHistoryResponse])
async def get_route_history(
    limit: int = 10,
    days: int = 30,
    db: AsyncSession = Depends(get_db),
) -> list[RouteHistoryResponse]:
    """Get recent route history.

    Args:
        limit: Maximum number of routes to return
        days: Number of days to look back
    """
    try:
        routes = await RouteHistoryRepository.get_recent_routes(db, limit=limit, days=days)
        return [RouteHistoryResponse.model_validate(r) for r in routes]

    except Exception as e:
        logger.error(f"Error fetching route history: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to fetch route history",
        ) from e


@router.get("/routes/{route_id}", response_model=RouteHistoryResponse)
async def get_route_by_id(
    route_id: str,
    db: AsyncSession = Depends(get_db),
) -> RouteHistoryResponse:
    """Get a specific route by ID."""
    try:
        route = await RouteHistoryRepository.get_route_history(db, route_id)
        if not route:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Route {route_id} not found",
            )

        return RouteHistoryResponse.model_validate(route)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching route {route_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to fetch route",
        ) from e


@router.patch("/routes/{route_id}/rating", response_model=RouteHistoryResponse)
async def update_route_rating(
    route_id: str,
    rating_data: RatingUpdate,
    db: AsyncSession = Depends(get_db),
) -> RouteHistoryResponse:
    """Update the user rating for a route."""
    try:
        route = await RouteHistoryRepository.update_rating(db, route_id, rating_data.rating)
        if not route:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Route {route_id} not found",
            )

        logger.info(f"Updated rating for route {route_id}: {rating_data.rating}/5")
        return RouteHistoryResponse.model_validate(route)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating rating for route {route_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update rating",
        ) from e


@router.get("/stats")
async def get_historical_stats(
    route_type: str | None = None,
    origin: str | None = None,
    destination: str | None = None,
    days: int = 90,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Get historical performance statistics.

    Args:
        route_type: Filter by route type
        origin: Filter by origin
        destination: Filter by destination
        days: Number of days to analyze
    """
    try:
        stats = await RouteHistoryRepository.get_historical_performance(
            session=db,
            route_type=route_type,
            origin=origin,
            destination=destination,
            days=days,
        )
        return stats

    except Exception as e:
        logger.error(f"Error fetching historical stats: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to fetch statistics",
        ) from e


# =============================================================================
# Feedback Endpoints
# =============================================================================


@router.post("/feedback", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
async def create_feedback(
    feedback_data: FeedbackCreate,
    db: AsyncSession = Depends(get_db),
) -> FeedbackResponse:
    """Create feedback for a route."""
    try:
        # Verify route exists
        route = await RouteHistoryRepository.get_route_history(db, feedback_data.route_id)
        if not route:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Route {feedback_data.route_id} not found",
            )

        feedback = await RouteFeedbackRepository.create_feedback(
            session=db,
            route_id=feedback_data.route_id,
            feedback_type=feedback_data.feedback_type,
            notes=feedback_data.notes,
        )

        logger.info(f"Created feedback for route {feedback_data.route_id}")
        return FeedbackResponse.model_validate(feedback)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error creating feedback: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create feedback",
        ) from e


@router.get("/feedback/{route_id}", response_model=list[FeedbackResponse])
async def get_feedback_for_route(
    route_id: str,
    db: AsyncSession = Depends(get_db),
) -> list[FeedbackResponse]:
    """Get all feedback for a specific route."""
    try:
        feedbacks = await RouteFeedbackRepository.get_feedback_for_route(db, route_id)
        return [FeedbackResponse.model_validate(f) for f in feedbacks]

    except Exception as e:
        logger.error(f"Error fetching feedback for route {route_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to fetch feedback",
        ) from e


@router.get("/feedback-summary")
async def get_feedback_summary(
    days: int = 30,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Get a summary of all feedback over a time period."""
    try:
        summary = await RouteFeedbackRepository.get_feedback_summary(db, days=days)
        return summary

    except Exception as e:
        logger.error(f"Error fetching feedback summary: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to fetch feedback summary",
        ) from e
