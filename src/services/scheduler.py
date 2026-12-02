"""Notification scheduler for bidirectional commute alerts."""

import logging

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from src.config import settings

logger = logging.getLogger(__name__)


class CommuteScheduler:
    """
    Scheduler for automated commute notifications.

    Handles:
    - Morning notification: Best route from home to work
    - Evening notification: Best route from work to home + when to leave
    """

    def __init__(self):
        self.scheduler = AsyncIOScheduler(timezone=settings.timezone)
        self.is_running = False

    def start(self):
        """Start the scheduler with configured jobs."""
        if self.is_running:
            logger.warning("Scheduler already running")
            return

        logger.info("Starting commute notification scheduler")

        # Parse notification times
        morning_hour, morning_minute = self._parse_time(settings.morning_notification_time)
        evening_hour, evening_minute = self._parse_time(settings.evening_notification_time)

        # Schedule morning commute notification (home -> work)
        self.scheduler.add_job(
            self.send_morning_notification,
            trigger=CronTrigger(
                hour=morning_hour,
                minute=morning_minute,
                timezone=settings.timezone,
            ),
            id="morning_commute",
            name="Morning Commute Notification",
            replace_existing=True,
        )

        # Schedule evening commute notification (work -> home)
        self.scheduler.add_job(
            self.send_evening_notification,
            trigger=CronTrigger(
                hour=evening_hour,
                minute=evening_minute,
                timezone=settings.timezone,
            ),
            id="evening_commute",
            name="Evening Commute Notification",
            replace_existing=True,
        )

        self.scheduler.start()
        self.is_running = True

        logger.info(
            f"Scheduled morning notification at {settings.morning_notification_time} "
            f"and evening notification at {settings.evening_notification_time}"
        )

    def stop(self):
        """Stop the scheduler."""
        if self.is_running:
            self.scheduler.shutdown()
            self.is_running = False
            logger.info("Scheduler stopped")

    async def send_morning_notification(self):
        """
        Send morning commute notification: Home -> Work.

        Uses arrival time-based scheduling:
        - Calculates when to leave to arrive at work by desired time
        - Provides route recommendation with departure time
        - Includes current conditions (weather, delays)
        """
        logger.info("Sending morning commute notification")

        try:
            from src.services.arrival_time import arrival_time_calculator

            # Calculate when to leave to arrive at work by desired time
            departure_calc = await arrival_time_calculator.calculate_departure_time(
                origin=settings.home_address,
                destination=settings.work_address,
                desired_arrival_time=settings.desired_work_arrival_time,
                include_buffer=True,
            )

            # Format notification message
            message = self._format_morning_message_with_departure(departure_calc)

            # Send via configured channels
            await self._send_notification(message, "morning")

        except Exception as e:
            logger.error(f"Error sending morning notification: {e}")

    async def send_evening_notification(self):
        """
        Send evening commute notification: Work -> Home.

        Uses arrival time-based scheduling:
        - Calculates when to leave work to arrive home by desired time
        - Provides route recommendation with departure time
        - Includes current conditions
        """
        logger.info("Sending evening commute notification")

        try:
            from src.services.arrival_time import arrival_time_calculator

            # Calculate when to leave to arrive home by desired time
            departure_calc = await arrival_time_calculator.calculate_departure_time(
                origin=settings.work_address,
                destination=settings.home_address,
                desired_arrival_time=settings.desired_home_arrival_time,
                include_buffer=True,
            )

            # Format notification message
            message = self._format_evening_message_with_departure(departure_calc)

            # Send via configured channels
            await self._send_notification(message, "evening")

        except Exception as e:
            logger.error(f"Error sending evening notification: {e}")

    def _format_morning_message_with_departure(self, departure_calc: dict) -> str:
        """
        Format morning notification with arrival time-based scheduling.

        Args:
            departure_calc: Result from arrival_time_calculator

        Returns:
            SMS-friendly notification message
        """
        arrival_time = departure_calc["desired_arrival_time"]
        departure_time = departure_calc["recommended_departure_time"]
        route_type = departure_calc["route_type"]
        travel_time = departure_calc["total_travel_time_minutes"]
        buffer = departure_calc["buffer_minutes"]
        reasoning = departure_calc["reasoning"]

        message = f"Good morning! To arrive at work by {arrival_time}:\n\n"
        message += f"⏰ LEAVE BY: {departure_time}\n"
        message += f"🚇 {route_type.upper()} - {travel_time} min"

        if buffer > 0:
            message += f" (+{buffer} min buffer)"
        message += "\n\n"

        # Add route details
        route_details = departure_calc.get("route_details", {})
        segments = route_details.get("segments", [])

        if segments:
            message += "Route:\n"
            for segment in segments:
                seg_type = segment.get("type", segment.get("mode", ""))
                duration = segment.get("duration", 0)
                description = segment.get("description", "")
                mode_emoji = self._get_mode_emoji(seg_type)
                message += f"{mode_emoji} {description} ({duration} min)\n"

        # Add weather impact
        weather = departure_calc.get("weather_impact", {})
        if weather and "temperature_f" in weather:
            temp = weather.get("temperature_f")
            condition = weather.get("current_condition", weather.get("condition"))
            message += f"\n🌤️  {temp:.0f}°F, {condition}\n"

            # Add weather warning if needed
            bike_impact = weather.get("bike_impact", {})
            if bike_impact.get("status") in ["poor", "not_recommended"]:
                message += f"⚠️  {bike_impact.get('reason', '')}\n"

        # Add reasoning
        if reasoning:
            message += f"\n💡 {reasoning}\n"

        # Add confidence indicator
        confidence = departure_calc.get("confidence", "medium")
        if confidence == "low":
            message += "\n⚠️ Time estimate is uncertain - leave extra early!\n"

        return message.strip()

    def _format_morning_message(self, result: dict) -> str:
        """Format morning notification message (SMS-friendly) - LEGACY."""
        route = result["recommended_route"]
        llm_analysis = result.get("llm_analysis", {})

        duration = route.get("duration_minutes", 0)
        route_name = route.get("name", "Unknown route")
        weather = result.get("weather", {})

        message = "Good morning! Your commute to work:\n\n"
        message += f"🚇 {route_name} - {duration} min\n"

        # Add segment details
        for segment in route.get("segments", []):
            mode_emoji = self._get_mode_emoji(segment.get("mode"))
            message += f"{mode_emoji} {segment.get('description', '')}\n"

        # Add weather
        if weather:
            temp = weather.get("temperature_f")
            condition = weather.get("condition")
            message += f"\n🌤️ {temp}°F, {condition}\n"

        # Add LLM reasoning if available
        reasoning = llm_analysis.get("reasoning")
        if reasoning:
            message += f"\n💡 {reasoning[:150]}...\n"

        return message.strip()

    def _format_evening_message_with_departure(self, departure_calc: dict) -> str:
        """
        Format evening notification with arrival time-based scheduling.

        Args:
            departure_calc: Result from arrival_time_calculator

        Returns:
            SMS-friendly notification message
        """
        arrival_time = departure_calc["desired_arrival_time"]
        departure_time = departure_calc["recommended_departure_time"]
        route_type = departure_calc["route_type"]
        travel_time = departure_calc["total_travel_time_minutes"]
        buffer = departure_calc["buffer_minutes"]
        reasoning = departure_calc["reasoning"]

        message = f"Time to head home! To arrive by {arrival_time}:\n\n"
        message += f"⏰ LEAVE BY: {departure_time}\n"
        message += f"🏠 {route_type.upper()} - {travel_time} min"

        if buffer > 0:
            message += f" (+{buffer} min buffer)"
        message += "\n\n"

        # Add route details
        route_details = departure_calc.get("route_details", {})
        segments = route_details.get("segments", [])

        if segments:
            message += "Route:\n"
            for segment in segments[:3]:  # First 3 segments
                seg_type = segment.get("type", segment.get("mode", ""))
                duration = segment.get("duration", 0)
                description = segment.get("description", "")
                mode_emoji = self._get_mode_emoji(seg_type)
                message += f"{mode_emoji} {description} ({duration} min)\n"

        # Add weather impact
        weather = departure_calc.get("weather_impact", {})
        if weather and "temperature_f" in weather:
            temp = weather.get("temperature_f")
            condition = weather.get("current_condition", weather.get("condition"))
            message += f"\n🌤️  {temp:.0f}°F, {condition}\n"

        # Add reasoning (shortened for evening)
        if reasoning:
            message += f"\n💡 {reasoning[:120]}\n"

        # Add confidence indicator
        confidence = departure_calc.get("confidence", "medium")
        if confidence == "low":
            message += "\n⚠️ Leave extra early - uncertain travel time!\n"

        return message.strip()

    def _format_evening_message(self, result: dict, departure_rec: dict) -> str:
        """Format evening notification message (SMS-friendly) - LEGACY."""
        route = result["recommended_route"]
        duration = route.get("duration_minutes", 0)
        route_name = route.get("name", "Unknown route")

        message = "Your commute home:\n\n"
        message += f"🏠 {route_name} - {duration} min\n"

        # Add departure recommendation
        dep_time = departure_rec.get("recommended_departure_time")
        if dep_time:
            message += f"\n⏰ Leave by: {dep_time}\n"
            dep_reasoning = departure_rec.get("reasoning")
            if dep_reasoning:
                message += f"   ({dep_reasoning[:100]})\n"

        # Add quick route summary
        for segment in route.get("segments", [])[:2]:  # Only first 2 segments
            mode_emoji = self._get_mode_emoji(segment.get("mode"))
            message += f"{mode_emoji} {segment.get('description', '')}\n"

        return message.strip()

    async def _send_notification(self, message: str, notification_type: str):
        """
        Send notification via configured channels.

        Currently supports:
        - SMS (via Twilio)
        - Email (TODO)
        - Push notification (TODO)
        """
        if not settings.enable_sms_notifications:
            logger.info(f"SMS disabled. Would send [{notification_type}]: {message}")
            return

        try:
            from twilio.rest import Client

            client = Client(settings.twilio_account_sid, settings.twilio_auth_token)
            msg = client.messages.create(
                body=message,
                from_=settings.twilio_phone_number,
                to=settings.recipient_phone_number,
            )
            logger.info(f"SMS sent via Twilio: {msg.sid}")
        except Exception as e:
            logger.error(f"Failed to send SMS: {e}")

    def _get_mode_emoji(self, mode: str) -> str:
        """Get emoji for transportation mode."""
        emoji_map = {
            "metro": "🚇",
            "bus": "🚌",
            "bike": "🚴",
            "walk": "🚶",
            "drive": "🚗",
        }
        return emoji_map.get(mode, "➡️")

    def _parse_time(self, time_str: str) -> tuple[int, int]:
        """Parse time string (HH:MM) to hour and minute."""
        parts = time_str.split(":")
        return int(parts[0]), int(parts[1])

    def get_next_run_times(self) -> dict:
        """Get next scheduled run times for each job."""
        if not self.is_running:
            return {}

        jobs = self.scheduler.get_jobs()
        return {
            job.id: job.next_run_time.isoformat() if job.next_run_time else None for job in jobs
        }


# Global scheduler instance
commute_scheduler = CommuteScheduler()
