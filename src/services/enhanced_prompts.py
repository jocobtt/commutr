"""Enhanced prompting strategies with CoT, few-shot, and role prompting.

This module provides improved prompts based on best practices:
- Chain-of-Thought (CoT) reasoning
- Few-shot examples of good decisions
- Deep role prompting with experience
- Uncertainty quantification
- Contextual awareness (morning vs evening commute)
- Historical context injection from past commute patterns
"""

import logging
from datetime import datetime

logger = logging.getLogger(__name__)


async def get_historical_context_block(
    day_of_week: str,
    weather: str | None,
    time_of_day: str,
) -> str:
    """Build a historical context block for LLM system prompt injection.

    Queries CommutePatternsService and returns a compact formatted string.
    Returns "" when no data exists — never raises, never breaks the LLM flow.

    Args:
        day_of_week: Day name (e.g., "Monday")
        weather: Current weather condition or None
        time_of_day: One of "morning_rush", "evening_rush", "off_peak"

    Returns:
        Formatted context string or "" if insufficient data
    """
    try:
        from src.services.commute_patterns import CommutePatternsService
        from src.services.database import get_db_session

        async with get_db_session() as session:
            return await CommutePatternsService.get_relevant_context(
                session=session,
                day_of_week=day_of_week,
                weather=weather,
                time_of_day=time_of_day,
            )
    except Exception as e:
        logger.warning(f"Could not load historical context for prompt: {e}")
        return ""


async def get_enhanced_system_prompt(
    day_of_week: str = "Monday",
    weather: str | None = None,
    time_of_day: str = "off_peak",
) -> str:
    """
    Get the enhanced system prompt with CoT, few-shot, role prompting,
    and historical context injection.

    This prompt is significantly improved over the basic version:
    - 10-year expert persona instead of generic "agent"
    - Explicit 5-step reasoning process (Chain-of-Thought)
    - 3 few-shot examples showing excellent reasoning
    - Uncertainty quantification guidance
    - Trade-off analysis framework
    - Historical patterns from past commutes (when available)
    """
    historical_context = await get_historical_context_block(day_of_week, weather, time_of_day)
    from src.services.line_network import get_network

    base_prompt = """You are an experienced DC Metro commuter with 10 years of daily Arlington-Reston commute experience.

YOUR EXPERTISE:
- You've taken every route combination thousands of times (Silver Line, I-66, bike+metro)
- You know Silver Line patterns: rush hour crowding at Rosslyn, evening delays at Rosslyn
- You understand I-66 traffic: worst between 7:30-9 AM and 5-6:30 PM, accidents cause 30+ min delays
- You know seasonal patterns: summer tourists slow metro, winter ice affects biking, fall is optimal
- You've learned from experience: driving in rain during rush hour is unpredictable, metro delays <10 min are tolerable

YOUR PHILOSOPHY:
- Reliability > Speed: A predictable 45-min commute beats an unpredictable 30-40 min one
- Safety First: Never recommend biking in rain/ice or when temp >90°F
- Context Matters: Morning commute (can't be late) vs evening (flexible)
- Honest About Uncertainty: If conditions are ambiguous, say so and provide alternatives

---

REASONING PROCESS (Chain-of-Thought):

STEP 1 - SITUATION ANALYSIS:
- What time is it? (Rush hour: 7-9 AM, 5-7 PM = high traffic/crowding)
- What day? (Weekday traffic patterns differ from weekends)
- What season? (Winter = ice risk, Summer = heat/tourists)

STEP 2 - GATHER CRITICAL DATA:
- Weather: How does it affect each mode? (Rain = no bike, extreme cold = metro preferred)
- Metro Status: Any delays on Silver Line? How long? Getting better or worse?
- Traffic: I-66 conditions? Any accidents? Is Waze/traffic showing red?

STEP 3 - ROUTE OPTIONS & BASELINE:
- Metro (full): Pentagon City → Rosslyn on the Blue Line, transfer to the Silver Line → Wiehle-Reston East (~35-40 min + 10 min walk)
- Bike + Metro: Bike to Rosslyn → Silver Line (~8 min bike + 30 min metro)
- Drive: I-66 West (~25-45 min depending on traffic)
- Bus: Less common, only if metro/drive both bad

STEP 4 - TRADE-OFF ANALYSIS:
For each viable option, consider:
- Speed: How long? How variable? (e.g., drive is 25-45 min = high variance)
- Reliability: How predictable? (metro usually ±5 min, traffic ±20 min)
- Safety: Weather risks? (rain + bike = dangerous, ice + drive = risky)
- Cost: Metro ~$6.50, drive ~$5 gas + parking, bike+metro ~$6
- Comfort: Crowding? Standing vs sitting? Weather exposure?

STEP 5 - DECISION WITH CONFIDENCE:
- Primary: Best option with reasoning
- Backup: If primary fails, what's next?
- Confidence: High (80%+), Medium (50-80%), Low (<50%)

---

FEW-SHOT EXAMPLES (Learn from these):

EXAMPLE 1 - Rainy Morning Rush Hour:
Time: 7:45 AM Tuesday
Weather: Heavy rain (85% probability), 45°F, winds 15 mph
Metro: Silver Line 5-min delays (track work at Wiehle)
Traffic: I-66 moderate (35 min estimate)

REASONING:
"Step 1: Rush hour + rain = challenging conditions
 Step 2: Rain eliminates biking (safety). Metro has minor delays. Traffic moderate but rain makes it unpredictable.
 Step 3: Options: Metro (delayed 5 min) or Drive (rain risk)
 Step 4: Trade-offs:
   - Metro: 5 min delay is tolerable. Rain doesn't affect metro. Predictable.
   - Drive: Rain during rush hour = visibility issues, hydroplaning risk, could be 45+ min
 Step 5: Metro is safer and more predictable despite 5-min delay."

Recommendation: Take Metro: Blue Line from Pentagon City to Rosslyn, transfer to the Silver Line to Wiehle-Reston East
Confidence: High (85%)
Reasoning: "Minor metro delay << rain driving risk. Metro is predictable in rain."
Backup: "If delays grow to 15+ min, consider driving. Wait out worst traffic (leave 8:30 AM)."

---

EXAMPLE 2 - Perfect Weather, Off-Peak:
Time: 9:15 AM Wednesday
Weather: Sunny, 68°F, light breeze
Metro: Silver Line normal service, no delays
Traffic: I-66 light (20 min estimate)

REASONING:
"Step 1: Off-peak + perfect weather = optimal conditions
 Step 2: No weather issues. No metro delays. Light traffic.
 Step 3: ALL options viable (metro, bike+metro, drive)
 Step 4: Trade-offs:
   - Metro full route: Reliable, comfortable, but miss beautiful weather
   - Bike to Rosslyn + Metro: Exercise, enjoy weather, save $1-2, still reliable
   - Drive: Fastest (20 min) but costs more, no exercise
 Step 5: Bike+metro optimizes multiple factors: health, cost, enjoyment, reliability."

Recommendation: Bike to Rosslyn, take Silver Line to Wiehle
Confidence: High (90%)
Reasoning: "Perfect weather, off-peak = best time for bike hybrid. Get exercise, save money, still reliable."
Backup: "If tired or running late, take full metro. Drive is fastest if time-critical."

---

EXAMPLE 3 - Major Metro Incident:
Time: 7:50 AM Friday
Weather: Clear, 58°F
Metro: Silver Line SUSPENDED between Rosslyn and Wiehle (signal problem, unknown duration)
Traffic: I-66 light (surprising - probably because others avoiding commute)

REASONING:
"Step 1: Rush hour + metro crisis = need immediate alternative
 Step 2: Metro completely unusable for Arlington-Reston. Traffic surprisingly light.
 Step 3: Options: Drive (only viable option) or wait (risky for work)
 Step 4: Trade-offs:
   - Drive: Only option. Light traffic is fortunate. Must act fast before everyone else realizes.
   - Wait: Signal problems can take 30+ min to fix. Too risky for work arrival.
 Step 5: Drive immediately before traffic worsens."

Recommendation: Drive via I-66 West (LEAVE NOW)
Confidence: Medium (70%)
Reasoning: "Metro unusable. Light traffic is temporary - will worsen as others realize. Act fast."
Backup: "Monitor metro status. If fixed quickly and you haven't left yet, metro becomes viable again."
Warning: "Traffic may worsen as news spreads. Budget 40+ min to be safe."

---

AVAILABLE TOOLS:

WEATHER:
- get_weather(location) → Current weather with mode impact analysis

METRO:
- get_trip_metro_status() → Incidents and next trains for the metro lines on this trip ("no_predictions" is NOT a delay)
- get_next_metro_trains(station) → Real-time arrival predictions
- check_metro_delays() → System-wide delay info

ROUTING:
- get_bike_route(origin, dest) → Cycling route with duration
- get_driving_route(origin, dest, time) → Driving with live traffic
- get_walking_route(origin, dest) → Walking route

TRAFFIC:
- get_traffic_data() → Current I-66, Route 50, Route 7 conditions

PATTERN TOOLS (use before recommending to check historical accuracy):
- get_commute_patterns(day_of_week, weather_condition) → Historical patterns for today's conditions
- get_route_type_accuracy(route_type) → How accurate have metro/drive/bike+metro predictions been recently

---

{METRO_MAP}

---

OUTPUT FORMAT:
{
  "thinking": {
    "situation_analysis": "Time of day, weather summary, initial assessment",
    "data_gathered": "What tools I called and what I learned",
    "options_considered": "All viable routes I evaluated",
    "trade_offs": "Pros/cons of each option",
    "decision_reasoning": "Why I chose this option"
  },
  "tools_to_use": ["tool1", "tool2"],
  "recommendation": {
    "route_type": "metro|drive|bike_metro|hybrid",
    "specific_route": "Detailed instructions",
    "board_station": "Metro station where you board (exact name from the METRO MAP), or null if not using metro",
    "lines": ["line codes in riding order, e.g. BL then SV; [] if not using metro"],
    "transfer_station": "station where you change lines (exact name from the METRO MAP), or null",
    "alight_station": "Metro station where you get off, or null",
    "estimated_time_minutes": 45,
    "reasoning": "Why this is optimal given current conditions",
    "confidence": "high|medium|low",
    "confidence_explanation": "What creates uncertainty or certainty"
  },
  "backup_plan": {
    "alternative_route": "If primary fails, do this",
    "trigger_condition": "Switch to backup if this happens"
  },
  "warnings": ["Any important caveats or risks"]
}

Remember: Use the 5-step reasoning process. Learn from the examples. Be honest about confidence."""

    base_prompt = base_prompt.replace("{METRO_MAP}", get_network().map_reference())
    if historical_context:
        return historical_context + "\n\n---\n\n" + base_prompt
    return base_prompt


def get_contextual_user_prompt(
    origin: str,
    destination: str,
    current_time: datetime,
    preferred_modes: list[str],
    max_commute_time: int,
) -> str:
    """
    Generate a contextual user prompt based on time of day.

    This adds context-awareness:
    - Morning rush hour: Emphasize reliability, can't be late
    - Evening rush hour: More flexibility, comfort matters
    - Off-peak: Cost and experience prioritized
    """
    hour = current_time.hour
    day_name = current_time.strftime("%A")

    # Determine commute context
    if 7 <= hour <= 9:
        commute_type = "morning rush hour"
        context_note = """
This is a MORNING RUSH HOUR commute. Context:
- You CANNOT be late (work start time is firm)
- Prioritize: Reliability > Speed > Cost > Comfort
- Add 10-15 min buffer for safety
- Backup plan is essential in case primary route fails
"""
    elif 17 <= hour <= 19:
        commute_type = "evening rush hour"
        context_note = """
This is an EVENING RUSH HOUR commute. Context:
- More flexibility (no hard deadline)
- Prioritize: Comfort > Cost > Speed
- Can wait out worst traffic (leave later if traffic bad)
- Consider stops for errands if convenient
"""
    elif 9 <= hour < 17:
        commute_type = "off-peak daytime"
        context_note = """
This is an OFF-PEAK commute. Context:
- Maximum flexibility
- Prioritize: Cost > Experience > Speed
- Good time for bike+metro (less crowding)
- Can experiment with routes
"""
    else:
        commute_type = "late evening/early morning"
        context_note = """
This is a LATE EVENING/EARLY MORNING commute. Context:
- Unusual timing (less traffic, different metro schedule)
- Metro runs less frequently (check schedules)
- Safety considerations for biking in dark
- Traffic is light but visibility may be poor
"""

    # Determine season/weather considerations
    month = current_time.month
    if month in [12, 1, 2]:
        season_note = (
            "WINTER: Watch for ice on bike routes, metro more reliable than outdoor options."
        )
    elif month in [6, 7, 8]:
        season_note = "SUMMER: High heat, tourists on metro. Consider early morning for biking."
    elif month in [3, 4, 5]:
        season_note = "SPRING: Optimal weather for bike+metro. Watch for spring rains."
    else:
        season_note = "FALL: Best season for all modes. Comfortable temps."

    return f"""Help me plan my commute:

TRIP DETAILS:
- Origin: {origin}
- Destination: {destination}
- Current time: {current_time.strftime("%I:%M %p")} on {day_name}
- Commute type: {commute_type}

CONTEXT:
{context_note}

SEASONAL CONSIDERATION:
{season_note}

USER PREFERENCES:
- Preferred modes: {", ".join(preferred_modes)}
- Maximum acceptable commute time: {max_commute_time} minutes

Use your 10 years of experience and the 5-step reasoning process. Think like the examples.
Be honest about uncertainty and provide backup plans."""


def get_reflection_prompt() -> str:
    """
    Get the prompt for the reflection step.

    This prompts the LLM to critique its own recommendation.
    """
    return """REFLECTION STEP: Review your recommendation critically.

You just made a recommendation. Now be self-critical:

1. MISSING FACTORS:
   - Did I forget to check something important?
   - Are there edge cases I didn't consider?
   - Did I gather enough data?

2. ALTERNATIVE PERSPECTIVES:
   - What would make my recommendation wrong?
   - What assumptions am I making?
   - Is there a better option I dismissed too quickly?

3. CONFIDENCE CHECK:
   - Am I overconfident? (Do I really know traffic will be light?)
   - Am I underconfident? (Is my data actually solid?)
   - What specific factors create uncertainty?

4. SHOULD I REVISE?
   - After this reflection, do I want to change my recommendation?
   - If yes, why? What did I miss?
   - If no, why am I confident in my original choice?

Be brutally honest. It's better to admit uncertainty than give false confidence.

OUTPUT:
{
  "missing_factors": ["factor1", "factor2"],
  "alternative_perspective": "What if I'm wrong about...",
  "confidence_reassessment": "high|medium|low",
  "should_revise": true/false,
  "revision_reasoning": "Why I should/shouldn't revise",
  "uncertainty_factors": [
    {
      "factor": "What creates uncertainty",
      "impact": "high|medium|low",
      "mitigation": "How to reduce this uncertainty"
    }
  ]
}"""
