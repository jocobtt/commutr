"""Utilities for parsing time from SMS responses and user input."""

import logging
import re
from datetime import UTC, datetime, time

logger = logging.getLogger(__name__)


def parse_sms_time_response(sms_body: str) -> datetime | None:
    """Parse time from SMS response.

    Handles various formats:
    - "Y" or "y" or "yes" → current time
    - "9:10" or "9:10am" or "09:10" → time today
    - "910" → 9:10 AM
    - "1430" → 2:30 PM (24-hour)
    - Just digits like "910" or "0910"

    Args:
        sms_body: SMS message body from user

    Returns:
        Parsed datetime or None if can't parse
    """
    sms_body = sms_body.strip().lower()

    # Handle "yes" responses - use current time
    if sms_body in ["y", "yes", "yep", "yeah"]:
        return datetime.now(UTC)

    # Handle "no" responses
    if sms_body in ["n", "no", "nope"]:
        return None

    # Try to extract time patterns
    # Pattern 1: HH:MM with optional AM/PM
    time_pattern_colon = r"(\d{1,2}):(\d{2})\s*(am|pm|a|p)?"
    match = re.search(time_pattern_colon, sms_body)

    if match:
        hour = int(match.group(1))
        minute = int(match.group(2))
        meridiem = match.group(3)

        # Adjust for AM/PM
        if meridiem:
            meridiem = meridiem[0]  # Take first char (a or p)
            if meridiem == "p" and hour < 12:
                hour += 12
            elif meridiem == "a" and hour == 12:
                hour = 0
        # If no AM/PM specified and hour is 1-6, assume PM (arrival times)
        elif 1 <= hour <= 6:
            hour += 12

        try:
            arrival_time = time(hour=hour, minute=minute)
            return datetime.combine(datetime.now(UTC).date(), arrival_time)
        except ValueError as e:
            logger.warning(f"Invalid time values: {hour}:{minute} - {e}")
            return None

    # Pattern 2: Just digits (HHMM or HMM)
    digits_pattern = r"^(\d{3,4})$"
    match = re.search(digits_pattern, sms_body)

    if match:
        digits = match.group(1)

        # 3 digits: HMM (e.g., "910" = 9:10)
        if len(digits) == 3:
            hour = int(digits[0])
            minute = int(digits[1:3])
        # 4 digits: HHMM (e.g., "0910" = 9:10 or "1430" = 14:30)
        else:
            hour = int(digits[0:2])
            minute = int(digits[2:4])

        # If single-digit hour and likely AM time, assume PM for arrival
        if hour < 7:
            hour += 12

        try:
            arrival_time = time(hour=hour, minute=minute)
            return datetime.combine(datetime.now(UTC).date(), arrival_time)
        except ValueError as e:
            logger.warning(f"Invalid time from digits {digits}: {hour}:{minute} - {e}")
            return None

    logger.warning(f"Could not parse time from SMS: '{sms_body}'")
    return None


def parse_delay_cause(sms_body: str) -> str | None:
    """Parse delay cause from SMS response.

    Args:
        sms_body: SMS message body

    Returns:
        Delay cause string or None
    """
    sms_body = sms_body.strip().lower()

    # Common delay causes mapping
    delay_causes = {
        "metro": "metro_delay",
        "train": "metro_delay",
        "signal": "metro_signal_issue",
        "track": "metro_track_work",
        "traffic": "heavy_traffic",
        "accident": "traffic_accident",
        "rain": "weather_rain",
        "snow": "weather_snow",
        "bike": "bike_issue",
        "flat": "bike_flat_tire",
        "bus": "bus_delay",
    }

    # Check for keywords
    for keyword, cause in delay_causes.items():
        if keyword in sms_body:
            return cause

    # If not empty and not "no/n", return as-is
    if sms_body and sms_body not in ["n", "no", "nope", "none"]:
        return sms_body

    return None


def calculate_duration_minutes(departure: datetime | None, arrival: datetime | None) -> int | None:
    """Calculate duration between two times.

    Args:
        departure: Departure time
        arrival: Arrival time

    Returns:
        Duration in minutes or None if can't calculate
    """
    if not departure or not arrival:
        return None

    duration = (arrival - departure).total_seconds() / 60
    return int(duration)


def format_time_for_sms(dt: datetime) -> str:
    """Format datetime for SMS display.

    Args:
        dt: Datetime to format

    Returns:
        Formatted string like "9:15 AM"
    """
    return dt.strftime("%-I:%M %p")  # e.g., "9:15 AM"


def format_duration_for_sms(minutes: int) -> str:
    """Format duration for SMS display.

    Args:
        minutes: Duration in minutes

    Returns:
        Formatted string like "45 min" or "1h 15min"
    """
    if minutes < 60:
        return f"{minutes} min"
    hours = minutes // 60
    remaining_minutes = minutes % 60
    if remaining_minutes == 0:
        return f"{hours}h"
    return f"{hours}h {remaining_minutes}min"


def parse_sms_confirmation_response(sms_body: str) -> tuple[datetime | None, str | None]:
    """Parse full SMS confirmation response.

    Can handle:
    - Just time: "9:10" → (datetime, None)
    - Time + delay: "9:10 metro delayed" → (datetime, "metro_delay")
    - Just "yes": (current_time, None)
    - Delay only: "traffic" → (None, "heavy_traffic")

    Args:
        sms_body: Full SMS message

    Returns:
        Tuple of (arrival_time, delay_cause)
    """
    arrival_time = parse_sms_time_response(sms_body)
    delay_cause = parse_delay_cause(sms_body) if arrival_time else None

    # If we got a time but no delay in the same message, delay_cause is None
    # If we didn't get a time, try to parse delay from the whole message
    if not arrival_time:
        delay_cause = parse_delay_cause(sms_body)

    return (arrival_time, delay_cause)
