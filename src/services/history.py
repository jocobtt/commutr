"""Repository layer for route history and feedback operations."""

import logging
from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from src.models.database import RouteFeedback, RouteHistory
from src.models.route import Route

logger = logging.getLogger(__name__)


class RouteHistoryRepository:
    """Repository for managing route history records."""

    @staticmethod
    async def create_route_history(
        session: AsyncSession,
        origin: str,
        destination: str,
        route: Route,
        weather_condition: str | None = None,
        departure_time: datetime | None = None,
        arrival_time: datetime | None = None,
    ) -> RouteHistory:
        """Create a new route history record.

        Args:
            session: Database session
            origin: Origin address
            destination: Destination address
            route: Route object with details
            weather_condition: Weather condition during route
            departure_time: When the route started
            arrival_time: When the route ended

        Returns:
            Created RouteHistory instance
        """
        # Serialize route to JSON for storage
        route_json = route.model_dump_json()

        # Determine route type from modes used
        route_type = "+".join([mode.value for mode in route.modes_used])

        history = RouteHistory(
            origin=origin,
            destination=destination,
            route_type=route_type,
            duration_predicted=int(route.total_duration_minutes),
            weather_condition=weather_condition,
            departure_time=departure_time,
            arrival_time=arrival_time,
            route_details_json=route_json,
        )

        # Calculate actual duration if both times are provided
        if departure_time and arrival_time:
            actual_duration = (arrival_time - departure_time).total_seconds() / 60
            history.duration_actual = int(actual_duration)

        session.add(history)
        await session.flush()  # Flush to get the ID
        logger.info(f"Created route history record: {history.id} ({route_type})")
        return history

    @staticmethod
    async def get_route_history(session: AsyncSession, route_id: str) -> RouteHistory | None:
        """Get a single route history record by ID.

        Args:
            session: Database session
            route_id: Route history ID

        Returns:
            RouteHistory instance or None if not found
        """
        result = await session.execute(
            select(RouteHistory)
            .where(RouteHistory.id == route_id)
            .options(selectinload(RouteHistory.feedback))
        )
        return result.scalar_one_or_none()

    @staticmethod
    async def get_recent_routes(
        session: AsyncSession, limit: int = 10, days: int = 30
    ) -> list[RouteHistory]:
        """Get recent route history records.

        Args:
            session: Database session
            limit: Maximum number of records to return
            days: Number of days to look back

        Returns:
            List of RouteHistory instances
        """
        cutoff_date = datetime.utcnow() - timedelta(days=days)
        result = await session.execute(
            select(RouteHistory)
            .where(RouteHistory.date >= cutoff_date)
            .order_by(RouteHistory.date.desc())
            .limit(limit)
            .options(selectinload(RouteHistory.feedback))
        )
        return list(result.scalars().all())

    @staticmethod
    async def update_rating(
        session: AsyncSession, route_id: str, rating: int
    ) -> RouteHistory | None:
        """Update the user rating for a route.

        Args:
            session: Database session
            route_id: Route history ID
            rating: Rating value (1-5)

        Returns:
            Updated RouteHistory instance or None if not found
        """
        history = await RouteHistoryRepository.get_route_history(session, route_id)
        if history:
            history.user_rating = rating
            await session.flush()
            logger.info(f"Updated rating for route {route_id}: {rating}/5")
        return history

    @staticmethod
    async def get_historical_performance(
        session: AsyncSession,
        route_type: str | None = None,
        origin: str | None = None,
        destination: str | None = None,
        days: int = 90,
    ) -> dict:
        """Get historical performance statistics for routes.

        Args:
            session: Database session
            route_type: Filter by route type (e.g., "metro", "bike+metro")
            origin: Filter by origin
            destination: Filter by destination
            days: Number of days to analyze

        Returns:
            Dictionary with performance statistics
        """
        cutoff_date = datetime.utcnow() - timedelta(days=days)

        # Build query with filters
        query = select(RouteHistory).where(RouteHistory.date >= cutoff_date)

        if route_type:
            query = query.where(RouteHistory.route_type == route_type)
        if origin:
            query = query.where(RouteHistory.origin == origin)
        if destination:
            query = query.where(RouteHistory.destination == destination)

        result = await session.execute(query)
        routes = list(result.scalars().all())

        if not routes:
            return {
                "total_routes": 0,
                "message": "No historical data available for these criteria",
            }

        # Calculate statistics
        total_routes = len(routes)
        routes_with_actual = [r for r in routes if r.duration_actual is not None]
        routes_with_rating = [r for r in routes if r.user_rating is not None]

        stats = {
            "total_routes": total_routes,
            "route_type": route_type,
            "days_analyzed": days,
        }

        # Duration statistics
        if routes_with_actual:
            actual_durations = [r.duration_actual for r in routes_with_actual]
            predicted_durations = [r.duration_predicted for r in routes_with_actual]
            differences = [
                actual - predicted
                for actual, predicted in zip(actual_durations, predicted_durations, strict=False)
            ]

            stats["duration"] = {
                "avg_actual_minutes": sum(actual_durations) / len(actual_durations),
                "avg_predicted_minutes": sum(predicted_durations) / len(predicted_durations),
                "avg_difference_minutes": sum(differences) / len(differences),
                "on_time_percentage": len([d for d in differences if d <= 5])
                / len(differences)
                * 100,
            }

        # Rating statistics
        if routes_with_rating:
            ratings = [r.user_rating for r in routes_with_rating]
            stats["ratings"] = {
                "average_rating": sum(ratings) / len(ratings),
                "total_rated": len(ratings),
                "distribution": {i: ratings.count(i) for i in range(1, 6) if ratings.count(i) > 0},
            }

        return stats


class RouteFeedbackRepository:
    """Repository for managing route feedback records."""

    @staticmethod
    async def create_feedback(
        session: AsyncSession,
        route_id: str,
        feedback_type: str,
        notes: str | None = None,
    ) -> RouteFeedback:
        """Create a new feedback record for a route.

        Args:
            session: Database session
            route_id: Route history ID to attach feedback to
            feedback_type: Type of feedback (e.g., "too_slow", "good", "uncomfortable")
            notes: Additional notes

        Returns:
            Created RouteFeedback instance
        """
        feedback = RouteFeedback(
            route_id=route_id,
            feedback_type=feedback_type,
            notes=notes,
        )
        session.add(feedback)
        await session.flush()
        logger.info(f"Created feedback for route {route_id}: {feedback_type}")
        return feedback

    @staticmethod
    async def get_feedback_for_route(session: AsyncSession, route_id: str) -> list[RouteFeedback]:
        """Get all feedback for a specific route.

        Args:
            session: Database session
            route_id: Route history ID

        Returns:
            List of RouteFeedback instances
        """
        result = await session.execute(
            select(RouteFeedback)
            .where(RouteFeedback.route_id == route_id)
            .order_by(RouteFeedback.created_at.desc())
        )
        return list(result.scalars().all())

    @staticmethod
    async def get_feedback_summary(session: AsyncSession, days: int = 30) -> dict:
        """Get a summary of feedback over a time period.

        Args:
            session: Database session
            days: Number of days to analyze

        Returns:
            Dictionary with feedback statistics
        """
        cutoff_date = datetime.utcnow() - timedelta(days=days)

        result = await session.execute(
            select(RouteFeedback).join(RouteHistory).where(RouteHistory.date >= cutoff_date)
        )
        feedbacks = list(result.scalars().all())

        if not feedbacks:
            return {"total_feedback": 0, "message": "No feedback data available"}

        # Count feedback by type
        feedback_counts = {}
        for feedback in feedbacks:
            feedback_counts[feedback.feedback_type] = (
                feedback_counts.get(feedback.feedback_type, 0) + 1
            )

        return {
            "total_feedback": len(feedbacks),
            "days_analyzed": days,
            "feedback_by_type": feedback_counts,
            "most_common": max(feedback_counts, key=feedback_counts.get)
            if feedback_counts
            else None,
        }
