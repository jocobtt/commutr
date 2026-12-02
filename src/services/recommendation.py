"""Repository layer for route recommendation operations."""

import json
import logging
from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from src.models.database import RouteHistory, RouteRecommendation
from src.models.route import Route

logger = logging.getLogger(__name__)


class RouteRecommendationRepository:
    """Repository for managing route recommendations."""

    @staticmethod
    async def create_recommendation(
        session: AsyncSession,
        origin: str,
        destination: str,
        route: Route,
        desired_arrival_time: datetime | None = None,
        recommended_departure_time: datetime | None = None,
        confidence_score: float | None = None,
        weather_condition: str | None = None,
        traffic_level: str | None = None,
        metro_status: dict | None = None,
        alternative_routes: list | None = None,
        llm_reasoning: str | None = None,
    ) -> RouteRecommendation:
        """Create a new route recommendation record.

        This should be called when the LLM makes a route recommendation,
        BEFORE sending it to the user.

        Args:
            session: Database session
            origin: Origin address
            destination: Destination address
            route: Recommended Route object
            desired_arrival_time: When user wants to arrive
            recommended_departure_time: When LLM says to leave
            confidence_score: LLM's confidence (0-1)
            weather_condition: Weather at recommendation time
            traffic_level: Expected traffic level
            metro_status: Dict of metro status/delays
            alternative_routes: List of alternative route options
            llm_reasoning: LLM's explanation for recommendation

        Returns:
            Created RouteRecommendation instance
        """
        # Serialize route to JSON
        route_json = route.model_dump_json()

        # Determine route type from modes used
        route_type = "+".join([mode.value for mode in route.modes_used])

        # Serialize optional JSON fields
        metro_status_json = json.dumps(metro_status) if metro_status else None
        alternative_routes_json = json.dumps(alternative_routes) if alternative_routes else None

        recommendation = RouteRecommendation(
            origin=origin,
            destination=destination,
            desired_arrival_time=desired_arrival_time,
            recommended_route_type=route_type,
            predicted_duration_minutes=int(route.total_duration_minutes),
            recommended_departure_time=recommended_departure_time,
            confidence_score=confidence_score,
            weather_at_recommendation=weather_condition,
            traffic_level=traffic_level,
            metro_status_json=metro_status_json,
            alternative_routes_json=alternative_routes_json,
            llm_reasoning=llm_reasoning,
            route_details_json=route_json,
        )

        session.add(recommendation)
        await session.flush()  # Flush to get the ID
        logger.info(
            f"Created recommendation: {recommendation.id} ({route_type}, "
            f"{int(route.total_duration_minutes)} min)"
        )
        return recommendation

    @staticmethod
    async def mark_notification_sent(
        session: AsyncSession,
        recommendation_id: str,
        notification_method: str = "sms",
    ) -> RouteRecommendation | None:
        """Mark that a notification was sent for this recommendation.

        Args:
            session: Database session
            recommendation_id: Recommendation ID
            notification_method: How it was sent (sms, email, push)

        Returns:
            Updated RouteRecommendation or None if not found
        """
        recommendation = await RouteRecommendationRepository.get_recommendation(
            session, recommendation_id
        )
        if recommendation:
            recommendation.notification_sent_at = datetime.utcnow()
            recommendation.notification_method = notification_method
            await session.flush()
            logger.info(f"Marked notification sent for recommendation {recommendation_id}")
        return recommendation

    @staticmethod
    async def link_to_actual_route(
        session: AsyncSession,
        recommendation_id: str,
        route_history_id: str,
        was_followed: bool = True,
    ) -> RouteRecommendation | None:
        """Link a recommendation to the actual route that was taken.

        Args:
            session: Database session
            recommendation_id: Recommendation ID
            route_history_id: Actual route history ID
            was_followed: Did user follow the recommendation?

        Returns:
            Updated RouteRecommendation or None if not found
        """
        recommendation = await RouteRecommendationRepository.get_recommendation(
            session, recommendation_id
        )
        if recommendation:
            recommendation.actual_route_id = route_history_id
            recommendation.was_followed = was_followed
            await session.flush()
            logger.info(
                f"Linked recommendation {recommendation_id} to route {route_history_id}, "
                f"followed={was_followed}"
            )
        return recommendation

    @staticmethod
    async def get_recommendation(
        session: AsyncSession, recommendation_id: str
    ) -> RouteRecommendation | None:
        """Get a single recommendation by ID.

        Args:
            session: Database session
            recommendation_id: Recommendation ID

        Returns:
            RouteRecommendation instance or None
        """
        result = await session.execute(
            select(RouteRecommendation)
            .where(RouteRecommendation.id == recommendation_id)
            .options(selectinload(RouteRecommendation.actual_route))
        )
        return result.scalar_one_or_none()

    @staticmethod
    async def get_recent_recommendations(
        session: AsyncSession, limit: int = 10, days: int = 30
    ) -> list[RouteRecommendation]:
        """Get recent recommendations.

        Args:
            session: Database session
            limit: Maximum number to return
            days: Number of days to look back

        Returns:
            List of RouteRecommendation instances
        """
        cutoff_date = datetime.utcnow() - timedelta(days=days)
        result = await session.execute(
            select(RouteRecommendation)
            .where(RouteRecommendation.created_at >= cutoff_date)
            .order_by(RouteRecommendation.created_at.desc())
            .limit(limit)
            .options(selectinload(RouteRecommendation.actual_route))
        )
        return list(result.scalars().all())

    @staticmethod
    async def get_unfollowed_recommendations(
        session: AsyncSession, days: int = 7
    ) -> list[RouteRecommendation]:
        """Get recommendations that haven't been linked to actual routes yet.

        This can help identify pending confirmations.

        Args:
            session: Database session
            days: Look back this many days

        Returns:
            List of unlinked recommendations
        """
        cutoff_date = datetime.utcnow() - timedelta(days=days)
        result = await session.execute(
            select(RouteRecommendation)
            .where(
                RouteRecommendation.created_at >= cutoff_date,
                RouteRecommendation.actual_route_id.is_(None),
                RouteRecommendation.notification_sent_at.isnot(None),
            )
            .order_by(RouteRecommendation.created_at.desc())
        )
        return list(result.scalars().all())

    @staticmethod
    async def get_recommendation_adherence_stats(session: AsyncSession, days: int = 90) -> dict:
        """Get statistics on how often recommendations are followed.

        Args:
            session: Database session
            days: Number of days to analyze

        Returns:
            Dict with adherence statistics
        """
        cutoff_date = datetime.utcnow() - timedelta(days=days)

        # Get all recommendations with decisions
        result = await session.execute(
            select(RouteRecommendation).where(
                RouteRecommendation.created_at >= cutoff_date,
                RouteRecommendation.was_followed.isnot(None),
            )
        )
        recommendations = list(result.scalars().all())

        if not recommendations:
            return {
                "total_recommendations": 0,
                "message": "No recommendation data with follow-up available",
            }

        total = len(recommendations)
        followed = sum(1 for r in recommendations if r.was_followed)
        adherence_rate = (followed / total) * 100

        # Break down by route type
        by_route_type = {}
        for rec in recommendations:
            route_type = rec.recommended_route_type
            if route_type not in by_route_type:
                by_route_type[route_type] = {"total": 0, "followed": 0}
            by_route_type[route_type]["total"] += 1
            if rec.was_followed:
                by_route_type[route_type]["followed"] += 1

        # Calculate adherence per route type
        for stats in by_route_type.values():
            stats["adherence_rate"] = (stats["followed"] / stats["total"]) * 100

        return {
            "total_recommendations": total,
            "followed": followed,
            "not_followed": total - followed,
            "adherence_rate": adherence_rate,
            "days_analyzed": days,
            "by_route_type": by_route_type,
        }

    @staticmethod
    async def get_prediction_accuracy_stats(
        session: AsyncSession,
        route_type: str | None = None,
        days: int = 90,
    ) -> dict:
        """Get prediction accuracy statistics by comparing recommendations to actual routes.

        Args:
            session: Database session
            route_type: Filter by route type
            days: Number of days to analyze

        Returns:
            Dict with prediction accuracy stats
        """
        cutoff_date = datetime.utcnow() - timedelta(days=days)

        # Build query for recommendations with actual routes
        query = (
            select(RouteRecommendation)
            .join(RouteHistory, RouteRecommendation.actual_route_id == RouteHistory.id)
            .where(
                RouteRecommendation.created_at >= cutoff_date,
                RouteHistory.duration_actual.isnot(None),
            )
            .options(selectinload(RouteRecommendation.actual_route))
        )

        if route_type:
            query = query.where(RouteRecommendation.recommended_route_type == route_type)

        result = await session.execute(query)
        recommendations = list(result.scalars().all())

        if not recommendations:
            return {
                "total_routes": 0,
                "message": "No completed routes with predictions available",
            }

        # Calculate statistics
        prediction_errors = []
        for rec in recommendations:
            if rec.actual_route and rec.actual_route.duration_actual:
                error = rec.actual_route.duration_actual - rec.predicted_duration_minutes
                prediction_errors.append(error)

        avg_error = sum(prediction_errors) / len(prediction_errors)
        on_time_count = sum(1 for e in prediction_errors if abs(e) <= 5)
        on_time_percentage = (on_time_count / len(prediction_errors)) * 100

        return {
            "total_routes": len(recommendations),
            "route_type": route_type,
            "days_analyzed": days,
            "avg_prediction_error_minutes": round(avg_error, 1),
            "on_time_percentage": round(on_time_percentage, 1),
            "interpretation": (
                "Predictions very accurate"
                if abs(avg_error) < 2
                else "Predictions generally accurate"
                if abs(avg_error) < 5
                else "Predictions often off"
                if abs(avg_error) < 10
                else "Predictions significantly off"
            ),
            "adjustment_suggestion": (
                f"Add {int(abs(avg_error))} min buffer" if avg_error > 5 else "No adjustment needed"
            ),
        }
