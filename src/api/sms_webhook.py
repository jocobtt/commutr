"""Twilio SMS webhook handler for arrival confirmations."""

import logging

from fastapi import APIRouter, Depends, Form, Response
from sqlalchemy.ext.asyncio import AsyncSession
from twilio.twiml.messaging_response import MessagingResponse

from src.models.database import RouteFeedback, RouteHistory
from src.services.database import get_db
from src.services.history import RouteHistoryRepository
from src.services.recommendation import RouteRecommendationRepository
from src.utils.time_parser import parse_sms_confirmation_response

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/sms", tags=["sms"])


@router.post("/arrival-confirmation")
async def handle_arrival_confirmation(
    From: str = Form(...),
    Body: str = Form(...),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Handle SMS arrival confirmation from user.

    Expected flow:
    1. System sends: "Did you arrive? Reply Y or time (9:10)"
    2. User replies: "9:10" or "Y" or "9:10 metro delayed"
    3. This endpoint processes the response

    Args:
        From: Phone number that sent the SMS
        Body: SMS message body
        db: Database session

    Returns:
        TwiML response
    """
    logger.info(f"SMS from {From}: {Body}")

    # Parse the SMS response
    arrival_time, delay_cause = parse_sms_confirmation_response(Body)

    # Create TwiML response
    resp = MessagingResponse()

    if not arrival_time:
        # Couldn't parse time - ask for clarification
        resp.message(
            "Sorry, couldn't understand that. Reply with arrival time like '9:10' or 'Y' for now."
        )
        return Response(content=str(resp), media_type="application/xml")

    try:
        # Find the most recent pending recommendation (no actual route linked yet)
        pending_recs = await RouteRecommendationRepository.get_unfollowed_recommendations(
            db, days=1
        )

        if not pending_recs:
            # No pending recommendations
            resp.message(
                f"Thanks! Arrived at {arrival_time.strftime('%-I:%M %p')}. "
                "No pending route to link this to."
            )
            return Response(content=str(resp), media_type="application/xml")

        # Use the most recent recommendation
        recommendation = pending_recs[0]

        # Calculate actual duration
        if recommendation.recommended_departure_time:
            actual_duration = int(
                (arrival_time - recommendation.recommended_departure_time).total_seconds() / 60
            )
        else:
            actual_duration = None

        # Create route history record
        route_history = RouteHistory(
            origin=recommendation.origin,
            destination=recommendation.destination,
            route_type=recommendation.recommended_route_type,
            duration_predicted=recommendation.predicted_duration_minutes,
            duration_actual=actual_duration,
            departure_time=recommendation.recommended_departure_time,
            arrival_time=arrival_time,
            weather_condition=recommendation.weather_at_recommendation,
            recommendation_id=recommendation.id,
            tracking_method="sms_confirmation",
        )

        # Calculate prediction error
        if actual_duration:
            route_history.prediction_error_minutes = (
                actual_duration - recommendation.predicted_duration_minutes
            )

        db.add(route_history)
        await db.flush()

        # Link recommendation to actual route
        await RouteRecommendationRepository.link_to_actual_route(
            db, recommendation.id, route_history.id, was_followed=True
        )

        # Add delay feedback if provided
        if delay_cause:
            feedback = RouteFeedback(
                route_id=route_history.id,
                delay_cause=delay_cause,
            )
            db.add(feedback)

        await db.commit()

        # Build response message
        arrived_str = arrival_time.strftime("%-I:%M %p")
        if actual_duration:
            prediction_error = route_history.prediction_error_minutes
            if abs(prediction_error) <= 3:
                accuracy_msg = "Right on time!"
            elif prediction_error > 0:
                accuracy_msg = f"{abs(prediction_error)} min slower than predicted"
            else:
                accuracy_msg = f"{abs(prediction_error)} min faster than predicted"

            response_text = (
                f"Thanks! Arrived at {arrived_str}. {actual_duration} min trip. {accuracy_msg}"
            )
        else:
            response_text = f"Thanks! Arrived at {arrived_str}."

        if delay_cause:
            response_text += f" Noted: {delay_cause}"

        resp.message(response_text)

        logger.info(
            f"Processed arrival confirmation: {arrived_str}, "
            f"duration={actual_duration}, error={prediction_error if actual_duration else 'N/A'}"
        )

    except Exception as e:
        logger.error(f"Error processing arrival confirmation: {e}", exc_info=True)
        resp.message(
            f"Thanks! Recorded arrival at {arrival_time.strftime('%-I:%M %p')}. "
            "(Had trouble saving details)"
        )

    return Response(content=str(resp), media_type="application/xml")


@router.post("/delay-feedback")
async def handle_delay_feedback(
    From: str = Form(...),
    Body: str = Form(...),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Handle SMS delay cause feedback.

    Expected flow after significant delay detected:
    1. System sends: "30 min longer than expected. Delay cause? (metro/traffic/N)"
    2. User replies: "metro signal problems"
    3. This endpoint processes the response

    Args:
        From: Phone number
        Body: SMS body
        db: Database session

    Returns:
        TwiML response
    """
    logger.info(f"Delay feedback from {From}: {Body}")

    resp = MessagingResponse()

    # Parse delay cause
    _, delay_cause = parse_sms_confirmation_response(Body)

    if not delay_cause or Body.strip().lower() in ["n", "no", "none"]:
        resp.message("Got it, thanks!")
        return Response(content=str(resp), media_type="application/xml")

    try:
        # Find most recent route without feedback
        recent_routes = await RouteHistoryRepository.get_recent_routes(db, limit=5, days=1)

        if not recent_routes:
            resp.message(f"Thanks! Noted: {delay_cause}")
            return Response(content=str(resp), media_type="application/xml")

        # Add feedback to most recent route
        route = recent_routes[0]
        feedback = RouteFeedback(
            route_id=route.id,
            delay_cause=delay_cause,
            notes=Body.strip(),
        )
        db.add(feedback)
        await db.commit()

        resp.message(f"Thanks! Recorded: {delay_cause}")
        logger.info(f"Added delay feedback to route {route.id}: {delay_cause}")

    except Exception as e:
        logger.error(f"Error saving delay feedback: {e}", exc_info=True)
        resp.message("Thanks for the feedback!")

    return Response(content=str(resp), media_type="application/xml")
