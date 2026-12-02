"""Tests for database operations."""

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.database import RouteHistory
from src.services.history import RouteFeedbackRepository, RouteHistoryRepository


@pytest.fixture
async def sample_route_history(db_session: AsyncSession) -> RouteHistory:
    """Create a sample route history record for testing."""
    history = RouteHistory(
        origin="South Arlington, VA",
        destination="Reston, VA",
        route_type="metro",
        duration_predicted=45,
        duration_actual=50,
        weather_condition="clear",
        departure_time=datetime.now(UTC) - timedelta(hours=1),
        arrival_time=datetime.now(UTC),
        user_rating=4,
    )
    db_session.add(history)
    await db_session.flush()
    return history


@pytest.mark.asyncio
async def test_create_route_history(db_session: AsyncSession):
    """Test creating a route history record."""
    history = RouteHistory(
        origin="Home",
        destination="Work",
        route_type="bike+metro",
        duration_predicted=30,
    )
    db_session.add(history)
    await db_session.flush()

    assert history.id is not None
    assert history.route_type == "bike+metro"
    assert history.duration_predicted == 30


@pytest.mark.asyncio
async def test_get_route_history(db_session: AsyncSession, sample_route_history: RouteHistory):
    """Test retrieving a route history record."""
    retrieved = await RouteHistoryRepository.get_route_history(db_session, sample_route_history.id)

    assert retrieved is not None
    assert retrieved.id == sample_route_history.id
    assert retrieved.route_type == "metro"


@pytest.mark.asyncio
async def test_get_recent_routes(db_session: AsyncSession):
    """Test retrieving recent routes."""
    # Create multiple routes
    for i in range(5):
        history = RouteHistory(
            origin="Home",
            destination="Work",
            route_type="metro",
            duration_predicted=30 + i,
        )
        db_session.add(history)
    await db_session.flush()

    # Retrieve recent routes
    routes = await RouteHistoryRepository.get_recent_routes(db_session, limit=3)

    assert len(routes) <= 3
    # Should be ordered by date descending (newest first)
    if len(routes) > 1:
        assert routes[0].date >= routes[1].date


@pytest.mark.asyncio
async def test_update_rating(db_session: AsyncSession, sample_route_history: RouteHistory):
    """Test updating a route rating."""
    new_rating = 5
    updated = await RouteHistoryRepository.update_rating(
        db_session, sample_route_history.id, new_rating
    )

    assert updated is not None
    assert updated.user_rating == new_rating


@pytest.mark.asyncio
async def test_get_historical_performance(db_session: AsyncSession):
    """Test getting historical performance statistics."""
    # Create multiple routes with different data
    for i in range(10):
        history = RouteHistory(
            origin="Home",
            destination="Work",
            route_type="metro",
            duration_predicted=30,
            duration_actual=30 + (i % 3),  # Vary actual duration
            user_rating=(i % 5) + 1,  # Ratings 1-5
            weather_condition="clear" if i % 2 == 0 else "rainy",
        )
        db_session.add(history)
    await db_session.flush()

    # Get performance stats
    stats = await RouteHistoryRepository.get_historical_performance(
        session=db_session,
        route_type="metro",
        days=30,
    )

    assert stats["total_routes"] == 10
    assert "duration" in stats
    assert "ratings" in stats
    assert stats["duration"]["avg_predicted_minutes"] == 30.0


@pytest.mark.asyncio
async def test_create_feedback(db_session: AsyncSession, sample_route_history: RouteHistory):
    """Test creating feedback for a route."""
    feedback = await RouteFeedbackRepository.create_feedback(
        session=db_session,
        route_id=sample_route_history.id,
        feedback_type="good",
        notes="Smooth commute, no delays",
    )

    assert feedback.id is not None
    assert feedback.route_id == sample_route_history.id
    assert feedback.feedback_type == "good"


@pytest.mark.asyncio
async def test_get_feedback_for_route(db_session: AsyncSession, sample_route_history: RouteHistory):
    """Test retrieving feedback for a specific route."""
    # Create multiple feedback items
    for feedback_type in ["good", "too_slow"]:
        await RouteFeedbackRepository.create_feedback(
            session=db_session,
            route_id=sample_route_history.id,
            feedback_type=feedback_type,
        )

    # Retrieve feedback
    feedbacks = await RouteFeedbackRepository.get_feedback_for_route(
        db_session, sample_route_history.id
    )

    assert len(feedbacks) == 2
    feedback_types = {f.feedback_type for f in feedbacks}
    assert "good" in feedback_types
    assert "too_slow" in feedback_types


@pytest.mark.asyncio
async def test_get_feedback_summary(db_session: AsyncSession):
    """Test getting feedback summary."""
    # Create routes with feedback
    for i in range(5):
        history = RouteHistory(
            origin="Home",
            destination="Work",
            route_type="metro",
            duration_predicted=30,
        )
        db_session.add(history)
        await db_session.flush()

        # Add feedback
        feedback_type = "good" if i % 2 == 0 else "too_slow"
        await RouteFeedbackRepository.create_feedback(
            session=db_session,
            route_id=history.id,
            feedback_type=feedback_type,
        )

    # Get summary
    summary = await RouteFeedbackRepository.get_feedback_summary(db_session, days=30)

    assert summary["total_feedback"] == 5
    assert "feedback_by_type" in summary
    assert summary["feedback_by_type"]["good"] == 3
    assert summary["feedback_by_type"]["too_slow"] == 2


@pytest.mark.asyncio
async def test_route_with_relationship(
    db_session: AsyncSession, sample_route_history: RouteHistory
):
    """Test that the relationship between route and feedback works."""
    # Create feedback
    await RouteFeedbackRepository.create_feedback(
        session=db_session,
        route_id=sample_route_history.id,
        feedback_type="comfortable",
    )

    # Reload the route with relationship
    route = await RouteHistoryRepository.get_route_history(db_session, sample_route_history.id)

    assert route is not None
    assert len(route.feedback) > 0
    assert route.feedback[0].feedback_type == "comfortable"
