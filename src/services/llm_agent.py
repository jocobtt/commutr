"""Agentic LLM with tool-calling capabilities for route optimization."""

import json
import logging
import re
from collections.abc import Callable
from contextvars import ContextVar
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from src.config import settings
from src.services.enhanced_prompts import (
    get_contextual_user_prompt,
    get_enhanced_system_prompt,
)
from src.utils.circuit_breaker import circuit_breaker

logger = logging.getLogger(__name__)


# The trip being optimised, so tools act on the request's origin/destination (not settings or a
# hardcoded default) and concurrent requests don't see each other's trip.
_current_trip: ContextVar[tuple[str, str] | None] = ContextVar("current_trip", default=None)


def _trip_endpoints() -> tuple[str, str]:
    trip = _current_trip.get()
    if trip:
        return trip
    return (settings.home_address or "South Arlington, VA", settings.work_address or "Reston, VA")


def _parse_json_reply(text: str) -> dict | None:
    """The JSON object in a model reply (whole text, or the outermost {...} inside it), or None."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        m = re.search(r"\{.*\}", text or "", re.DOTALL)
        if not m:
            return None
        try:
            data = json.loads(m.group())
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, dict) else None


def _tool_name(raw: object) -> str:
    """Bare tool name from what a model wrote: 'get_weather("Vienna")' -> 'get_weather'."""
    m = re.match(r"\s*([A-Za-z_]\w*)", str(raw))
    return m.group(1) if m else str(raw)


class AgenticLLM:
    """
    Agentic LLM that can use tools to gather information and make decisions.

    The LLM has access to:
    - get_weather: Fetch current weather conditions
    - get_transit_delays: Check WMATA service status
    - get_route_option: Get details for a specific route type
    - get_traffic_data: Check current traffic conditions

    The LLM decides which tools to use and how to use them.
    """

    def __init__(self):
        self.provider = settings.llm_provider
        self.model = settings.llm_model
        self.base_url = settings.llm_base_url
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.llm_max_tokens
        self.tools = self._register_tools()

    def _register_tools(self) -> dict[str, Callable]:
        """Register available tools the LLM can call."""
        from src.services.enhanced_tools import get_enhanced_tools

        # Base tools
        base_tools = {
            "get_weather": self.get_weather,
            "get_transit_delays": self.get_transit_delays,
            "get_route_option": self.get_route_option,
            "get_traffic_data": self.get_traffic_data,
            # WMATA-specific tools
            "get_trip_metro_status": self.get_trip_metro_status,
            "get_silver_line_status": self.get_silver_line_status,
            "get_next_metro_trains": self.get_next_metro_trains,
            "check_metro_delays": self.check_metro_delays,
            # Mapbox routing tools
            "get_bike_route": self.get_bike_route,
            "get_driving_route": self.get_driving_route,
            "get_walking_route": self.get_walking_route,
        }

        # Enhanced granular tools (Section 1.2 from improvements.md)
        enhanced_tools = get_enhanced_tools()

        # Merge both tool sets
        tools = {**base_tools, **enhanced_tools}
        # The loop calls tools without arguments, so the generic per-line tool would always report
        # Silver. In the agent, "metro status" means the lines on this trip.
        # check_metro_delays/get_transit_delays report every alert on the whole system, which the
        # model mistakes for problems on its trip; here they report this trip only.
        for name in ("get_metro_status", "check_metro_delays", "get_transit_delays"):
            tools[name] = self.get_trip_metro_status
        return tools

    async def optimize_route(
        self,
        origin: str,
        destination: str,
        current_time: datetime | None = None,
        enable_tracing: bool = True,
    ) -> dict[str, Any]:
        """
        Let the LLM agent decide how to find the best route.

        The LLM will:
        1. Analyze the routing task
        2. Decide which data it needs (weather? delays? traffic?)
        3. Call appropriate tools to gather information
        4. Synthesize a recommendation

        With ReAct pattern:
        - Follows Observation → Thought → Action loop
        - Structured reasoning trajectory saved for analysis
        - Full transparency into decision-making process

        Args:
            origin: Starting location
            destination: Destination location
            current_time: Current time (defaults to now)
            enable_tracing: Whether to save structured ReAct trajectory (default: True)

        Returns:
            Dict with route recommendation and LLM's reasoning

        Example:
            >>> result = await llm.optimize_route(
            ...     "South Arlington, VA",
            ...     "Reston, VA",
            ...     enable_tracing=True,  # Save reasoning trajectory
            ... )
            >>> print(result["recommendation"]["route_type"])
            'metro'
            >>> print(result["react_trajectory"]["saved_to"])
            'data/trajectories/react_trajectory_route_20260110_080000.json'
        """
        time = current_time or datetime.now(tz=ZoneInfo("America/New_York"))

        # Derive time-of-day context for historical prompt injection
        day_of_week = time.strftime("%A")
        hour = time.hour
        if 7 <= hour <= 9:
            time_of_day = "morning_rush"
        elif 17 <= hour <= 19:
            time_of_day = "evening_rush"
        else:
            time_of_day = "off_peak"

        # Initial prompt for the LLM (async — injects historical context when available)
        system_prompt = await get_enhanced_system_prompt(
            day_of_week=day_of_week,
            time_of_day=time_of_day,
        )
        #         system_prompt = """You are an expert transit routing agent for the Washington DC area, specializing in the South Arlington to Reston commute.

        # You have access to GRANULAR, COMPOSABLE TOOLS (each does ONE thing well):

        # WEATHER TOOLS:
        # - get_weather(location) - Current weather with transportation mode impact analysis

        # METRO-SPECIFIC TOOLS:
        # - get_metro_status(line) - Status for specific line (Silver, Blue, Orange, etc.)
        # - get_silver_line_status() - Comprehensive Silver Line info with next trains
        # - get_next_metro_trains(station) - Next trains from a specific station
        # - get_metro_crowding(line, time) - Predicted crowding at specific time
        # - check_metro_delays() - General Metro delay check

        # BUS TOOLS:
        # - get_bus_status(route) - Status for specific bus route

        # ROUTING TOOLS:
        # - get_bike_route(origin, destination) - Cycling route (personal bike)
        # - get_driving_route(origin, destination, departure_time) - Driving with real-time traffic
        # - get_walking_route(origin, destination) - Walking with custom speed (14-17 min/mile)

        # LOCATION-AWARE TOOLS:
        # - get_nearest_metro_station(location) - Find closest station with distance
        # - get_bike_parking_availability(station) - Check bike parking at Metro station
        # - get_car_parking_availability(location) - Check car parking availability

        # TIME-AWARE TOOLS:
        # - get_traffic_forecast(route, departure_time) - Future traffic prediction
        # - get_metro_crowding(line, time) - Rush hour crowding prediction

        # PERSONALIZATION TOOLS:
        # - get_user_walking_speed() - User's actual pace (14-17 min/mile)
        # - get_user_preferences() - User's routing preferences
        # - get_historical_route_performance(route_id) - Past performance of this route

        # BEST PRACTICES:
        # 1. Use SPECIFIC tools rather than generic ones (get_metro_status("Silver") vs get_transit_delays())
        # 2. Combine multiple tools for better decisions
        # 3. Consider time-aware tools for rush hour analysis
        # 4. Use personalization tools to tailor recommendations

        # Your task: Find the best commute route. Think step-by-step:
        # 1. What specific information do I need?
        # 2. Which SPECIFIC tools will give me that info?
        # 3. Call the most relevant tools
        # 4. Synthesize data into recommendation

        # Respond in this format:
        # {
        #     "thinking": "Your reasoning process",
        #     "tools_to_use": ["tool1", "tool2"],
        #     "recommendation": {
        #         "route_type": "metro|drive|bike|hybrid",
        #         "reasoning": "Why this is best",
        #         "concerns": ["any concerns"],
        #         "confidence": "high|medium|low"
        #     }
        # }"""

        #         user_prompt = f"""Find the best route from {origin} to {destination} at {time.strftime("%I:%M %p")}.

        # Consider the time of day, weather, delays, and user preferences:
        # - Preferred modes: {", ".join(settings.preferred_modes)}
        # - Max commute time: {settings.max_commute_time_minutes} minutes"""
        user_prompt = get_contextual_user_prompt(
            origin,
            destination,
            time,
            preferred_modes=settings.preferred_modes,
            max_commute_time=settings.max_commute_time_minutes,
        )

        # Run the agentic loop with ReAct tracing
        token = _current_trip.set((origin, destination))
        try:
            result = await self._agentic_loop(
                system_prompt,
                user_prompt,
                enable_tracing=enable_tracing,
                task_id=re.sub(
                    r"[^A-Za-z0-9_-]+",
                    "_",
                    f"route_{origin[:10]}_{destination[:10]}_{time.strftime('%H%M')}",
                ),
                task_type="standard",
            )
        finally:
            _current_trip.reset(token)

        return result

    async def optimize_route_with_tree_of_thoughts(
        self,
        origin: str,
        destination: str,
        current_time: datetime | None = None,
        max_paths: int = 3,
        max_depth: int = 4,
        beam_width: int = 2,
    ) -> dict[str, Any]:
        """
        Optimize route using Tree of Thoughts pattern.

        Explores multiple reasoning paths simultaneously (like a chess engine):
        - Path A: Prioritize speed → check traffic → recommend fastest
        - Path B: Prioritize reliability → check metro → recommend consistent
        - Path C: Prioritize safety → check weather → recommend safest

        This approach is more thorough than single-path reasoning and handles
        uncertainty better by exploring alternatives.

        Args:
            origin: Starting location
            destination: Destination location
            current_time: Current time (defaults to now)
            max_paths: Number of initial reasoning paths to explore (default: 3)
            max_depth: Maximum thinking steps per path (default: 4)
            beam_width: How many paths to keep at each level (default: 2)

        Returns:
            Dict with best recommendation and exploration metadata

        Example:
            >>> result = await llm.optimize_route_with_tree_of_thoughts(
            ...     "South Arlington, VA",
            ...     "Reston, VA",
            ...     max_paths=3,  # Explore 3 different priorities
            ... )
            >>> print(result["recommendation"]["route_type"])
            'metro'
            >>> print(result["best_path_id"])
            'path_1_reliability'
        """
        from src.services.tree_of_thoughts import TreeOfThoughts

        # Create ToT explorer
        tot = TreeOfThoughts(
            llm_agent=self,
            max_paths=max_paths,
            max_depth=max_depth,
            beam_width=beam_width,
        )

        # Explore multiple reasoning paths
        result = await tot.explore(origin, destination, current_time)

        return result

    async def optimize_route_with_self_consistency(
        self,
        origin: str,
        destination: str,
        current_time: datetime | None = None,
        n_samples: int = 3,
        voting_strategy: str = "majority",
        use_tree_of_thoughts: bool = False,
    ) -> dict[str, Any]:
        """
        Optimize route using Self-Consistency pattern.

        Generates N independent recommendations and aggregates using voting:
        - Run 1: "Metro" (confidence: 0.8)
        - Run 2: "Metro" (confidence: 0.9)
        - Run 3: "Drive" (confidence: 0.7)

        Result: "Metro" wins (2/3 votes, 67% agreement)

        This approach:
        - Reduces randomness/hallucination (wisdom of crowds)
        - Provides uncertainty quantification (agreement score)
        - Works with any reasoning pattern (standard or ToT)

        Args:
            origin: Starting location
            destination: Destination location
            current_time: Current time (defaults to now)
            n_samples: Number of independent samples (default: 3, recommend 3-5)
            voting_strategy: How to aggregate results
                - "majority": Simple majority vote (default)
                - "highest_confidence": Pick single most confident
                - "weighted": Weight votes by confidence scores
            use_tree_of_thoughts: Use ToT for each sample (slower but higher quality)

        Returns:
            Dict with aggregated recommendation and self-consistency metadata

        Example:
            >>> # Basic self-consistency
            >>> result = await llm.optimize_route_with_self_consistency(
            ...     "South Arlington, VA",
            ...     "Reston, VA",
            ...     n_samples=5,  # Generate 5 independent recommendations
            ... )
            >>> print(result["recommendation"]["route_type"])
            'metro'
            >>> print(result["agreement_score"])
            0.8  # 80% agreement = high confidence
            >>> print(result["uncertainty"])
            'low'  # Low uncertainty due to high agreement

            >>> # Combine with Tree of Thoughts for maximum quality
            >>> result = await llm.optimize_route_with_self_consistency(
            ...     "South Arlington, VA",
            ...     "Reston, VA",
            ...     n_samples=3,
            ...     use_tree_of_thoughts=True,  # Each sample uses ToT
            ... )
        """
        from src.services.self_consistency import generate_with_self_consistency

        result = await generate_with_self_consistency(
            llm_agent=self,
            origin=origin,
            destination=destination,
            current_time=current_time,
            n_samples=n_samples,
            voting_strategy=voting_strategy,
            use_tree_of_thoughts=use_tree_of_thoughts,
        )

        # Convert to dict format
        return result.to_dict()

    async def _agentic_loop(
        self,
        system_prompt: str,
        user_prompt: str,
        max_iterations: int = 5,
        enable_reflection: bool = True,
        enable_planning: bool = True,
        enable_tracing: bool = True,
        task_id: str | None = None,
        task_type: str = "standard",
    ) -> dict[str, Any]:
        """
        IMPROVED Agentic loop with reflection, planning, and structured ReAct tracing.

        New Features (Section 1.3 + 10.1):
        1. Multi-step planning for complex decisions
        2. Reflection step to review recommendations
        3. Uncertainty quantification
        4. Structured ReAct tracing (Observation → Thought → Action)
        5. Action trajectory logging for analysis

        Flow:
        1. [NEW] LLM creates a plan if task is complex
        2. LLM decides which tools to call (or executes plan)
        3. Execute tools
        4. Feed results back to LLM
        5. LLM makes recommendation
        6. [NEW] LLM reflects on its recommendation
        7. [NEW] LLM revises if needed
        8. [NEW] Save ReAct trajectory for analysis

        Args:
            system_prompt: System prompt for LLM
            user_prompt: User's task/question
            max_iterations: Maximum number of reasoning iterations
            enable_reflection: Whether to enable reflection step
            enable_planning: Whether to enable planning step
            enable_tracing: Whether to enable structured ReAct tracing
            task_id: Optional task identifier for tracing

        Returns:
            Dict with recommendation, reflection, and trajectory (if tracing enabled)
        """
        from src.services.model_router import TaskType, get_fallback_models
        from src.services.react_tracer import get_tracer

        # Resolve models for this task type
        try:
            task_type_enum = TaskType(task_type)
        except (ValueError, TypeError):
            logger.warning(
                "Invalid task_type %r provided to optimize_route; defaulting to TaskType.STANDARD",
                task_type,
            )
            task_type_enum = TaskType.STANDARD

        _models = get_fallback_models(task_type_enum)
        # First model is preferred; the next one (if any) is used on error.
        _preferred_model = _models[0]
        _fallback_model = _models[1] if len(_models) > 1 else _models[0]

        conversation = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        tool_results = {}
        final_recommendation = None
        reflection_result = None

        # Start ReAct tracing if enabled
        tracer = None
        trajectory = None
        if enable_tracing:
            tracer = get_tracer()
            task_id = (
                task_id
                or f"route_{datetime.now(tz=ZoneInfo('America/New_York')).strftime('%Y%m%d_%H%M%S')}"
            )
            trajectory = tracer.start_trajectory(
                task_id=task_id,
                task_description=user_prompt[:200],  # First 200 chars
                enable_planning=enable_planning,
                enable_reflection=enable_reflection,
            )

        # Step 1: Check if LLM wants to create a plan first
        if enable_planning:
            plan = await self._create_plan(conversation)
            if plan:
                logger.info(f"LLM created plan with {len(plan.get('steps', []))} steps")
                conversation.append(
                    {"role": "assistant", "content": f"Plan created: {json.dumps(plan)}"}
                )

        # Step 2-5: Standard agentic loop (with tool calling)
        for iteration in range(max_iterations):
            logger.info(f"Agentic iteration {iteration + 1}/{max_iterations}")

            # Get LLM response (try preferred model, fall back on error)
            try:
                llm_response = await self._call_llm_with_tools(
                    conversation, tool_results, model=_preferred_model
                )
            except Exception:
                llm_response = await self._call_llm_with_tools(
                    conversation, tool_results, model=_fallback_model
                )

            response_data = _parse_json_reply(llm_response)
            if response_data is None:
                logger.warning(f"Invalid JSON from LLM: {llm_response[:200]}")
                # Ask once per iteration for a clean reply instead of abandoning the run
                conversation.append({"role": "assistant", "content": llm_response})
                conversation.append(
                    {
                        "role": "user",
                        "content": "Your last reply was not valid JSON. Reply again with ONLY the "
                        "JSON object, no extra text.",
                    }
                )
                continue

            # Extract ReAct components for tracing
            thought = response_data.get("thinking", "Analyzing situation")
            reasoning = response_data.get("reasoning", "")
            confidence = response_data.get("confidence_score", 0.7)

            # Check if LLM wants to use tools
            tools_to_use = response_data.get("tools_to_use", [])

            if not tools_to_use:
                # LLM has made a decision
                logger.info("LLM reached decision")
                final_recommendation = response_data.get("recommendation", response_data)

                # Log final step in trajectory
                if tracer and trajectory:
                    tracer.log_step(
                        observation=f"Gathered {len(tool_results)} tool results",
                        thought=thought,
                        action=None,  # None = conclude
                        reasoning="Sufficient information to make recommendation",
                        confidence=confidence,
                    )
                break

            # Log ReAct step before executing tools
            if tracer and trajectory:
                observation = (
                    f"Previous tools: {list(tool_results.keys())}"
                    if tool_results
                    else "Starting analysis"
                )
                tracer.log_step(
                    observation=observation,
                    thought=thought,
                    action=", ".join(tools_to_use),
                    action_input={"tools": tools_to_use},
                    reasoning=reasoning,
                    confidence=confidence,
                )

            # Execute tools
            logger.info(f"Executing tools: {tools_to_use}")
            ran_new = False
            for raw_tool_name in tools_to_use:
                tool_name = _tool_name(raw_tool_name)
                if tool_name not in self.tools:
                    # Tell the model, otherwise it re-requests the same unknown tool forever
                    tool_results[str(raw_tool_name)] = {
                        "error": f"unknown tool; available tools: {sorted(self.tools)}"
                    }
                    continue
                if tool_name in tool_results or any(
                    k.startswith(f"{tool_name}_") for k in tool_results
                ):
                    continue  # already have this result
                ran_new = True
                if tool_name == "get_route_option":
                    # Need to get all main route options
                    for mode in ["metro", "drive", "bike_metro"]:
                        tool_results[f"{tool_name}_{mode}"] = await self.tools[tool_name](mode)
                else:
                    tool_results[tool_name] = await self.tools[tool_name]()

            # Add tool results to conversation
            tool_summary = f"\nTool results:\n{json.dumps(tool_results, indent=2)}"
            conversation.append({"role": "assistant", "content": llm_response})
            conversation.append({"role": "user", "content": tool_summary})
            if not ran_new:
                conversation.append(
                    {
                        "role": "user",
                        "content": "You already have every result you asked for. Make your final "
                        'recommendation now, with "tools_to_use": [].',
                    }
                )

        # Step 6: Reflection step (NEW!)
        if enable_reflection and final_recommendation:
            logger.info("Starting reflection step")
            reflection_result = await self._reflect_on_recommendation(
                conversation, final_recommendation, tool_results
            )

            # Step 7: Revise if needed
            if reflection_result and reflection_result.get("should_revise"):
                logger.info("LLM decided to revise recommendation after reflection")
                # Give LLM one more chance to revise
                revision_prompt = f"""Based on your reflection, you identified these improvements:
{json.dumps(reflection_result.get("improvements", []))}

Please provide a REVISED recommendation incorporating these insights."""

                conversation.append({"role": "user", "content": revision_prompt})
                try:
                    revised_response = await self._call_llm_with_tools(
                        conversation, tool_results, model=_preferred_model
                    )
                except Exception:
                    revised_response = await self._call_llm_with_tools(
                        conversation, tool_results, model=_fallback_model
                    )

                try:
                    revised_data = json.loads(revised_response)
                    final_recommendation = revised_data.get("recommendation", final_recommendation)
                    logger.info("Recommendation revised after reflection")
                except json.JSONDecodeError:
                    logger.warning("Could not parse revised recommendation, using original")

        # Complete ReAct trajectory
        trajectory_path = None
        if tracer and trajectory and final_recommendation:
            trajectory_path = tracer.complete_trajectory(
                recommendation=final_recommendation,
                reflection=reflection_result,
                success=True,
            )

        # Return comprehensive result
        result = {
            "recommendation": final_recommendation,
            "reflection": reflection_result,
            "tool_results": tool_results,
            "iterations_used": iteration + 1 if "iteration" in locals() else 0,
            "with_reflection": enable_reflection,
            "with_planning": enable_planning,
        }

        # Add trajectory info if tracing was enabled
        if enable_tracing and trajectory:
            result["react_trajectory"] = {
                "task_id": trajectory.task_id,
                "num_steps": len(trajectory.steps),
                "saved_to": str(trajectory_path) if trajectory_path else None,
                "avg_confidence": (
                    sum(s.confidence for s in trajectory.steps) / len(trajectory.steps)
                    if trajectory.steps
                    else 0.0
                ),
            }

        return result

    @circuit_breaker(
        name="llm_api",
        failure_threshold=3,
        timeout=300.0,  # 5 minutes
    )
    async def _call_llm_with_tools(
        self,
        conversation: list[dict[str, str]],
        tool_results: dict[str, Any],
        model: str | None = None,
    ) -> str:
        """Call LLM with conversation history and tool results.

        Protected by circuit breaker - if LLM fails 3 times,
        circuit opens for 5 minutes.

        Args:
            conversation: Current conversation history
            tool_results: Tool results accumulated so far
            model: Override model name (uses self.model if None)
        """
        # Build complete prompt
        messages_text = "\n\n".join(
            [f"{msg['role'].upper()}: {msg['content']}" for msg in conversation]
        )

        prompt = f"""{messages_text}

Available tool results so far:
{json.dumps(tool_results, indent=2)}

Respond in JSON format."""

        # Call Ollama
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": model or self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
            "format": "json",
        }

        async with httpx.AsyncClient(timeout=180.0) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
            if data.get("done_reason") == "length":
                logger.warning(
                    f"LLM reply hit the {self.max_tokens}-token limit and is probably truncated; "
                    "raise LLM_MAX_TOKENS"
                )
            return data.get("response", "{}")

    async def _create_plan(self, conversation: list[dict[str, str]]) -> dict[str, Any] | None:
        """
        Ask LLM to create a multi-step plan for complex routing decisions.

        NEW FEATURE (Section 1.3): Multi-step planning

        Args:
            conversation: Current conversation history

        Returns:
            Plan dict or None if task is simple
        """
        logger.info("Asking LLM to create plan")

        planning_prompt = """Before making a recommendation, create a step-by-step PLAN.

A plan is needed if the routing decision is complex (multiple factors to consider).
If the task is simple, respond with {"needs_plan": false}.

If a plan is needed, respond with:
{
    "needs_plan": true,
    "plan": {
        "goal": "Find best route considering all factors",
        "steps": [
            {
                "step_number": 1,
                "action": "Check weather conditions",
                "tools_needed": ["get_weather"],
                "expected_outcome": "Know if weather affects route choice"
            },
            {
                "step_number": 2,
                "action": "Check Metro status if weather is bad",
                "tools_needed": ["get_metro_status"],
                "condition": "if weather unsuitable for biking",
                "expected_outcome": "Know if Metro is running normally"
            }
        ]
    }
}

Create your plan now (or indicate no plan needed):"""

        # Call LLM
        messages_text = "\n\n".join(
            [f"{msg['role'].upper()}: {msg['content']}" for msg in conversation]
        )

        prompt = f"{messages_text}\n\n{planning_prompt}"

        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.3,  # Lower for planning
                "num_predict": 1000,
            },
            "format": "json",
        }

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                result = json.loads(data.get("response", "{}"))

                if result.get("needs_plan"):
                    return result.get("plan")
                logger.info("LLM determined plan not needed")
                return None

        except Exception as e:
            logger.error(f"Error creating plan: {e}")
            return None

    async def _reflect_on_recommendation(
        self,
        conversation: list[dict[str, str]],
        recommendation: dict[str, Any],
        tool_results: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Ask LLM to reflect on its own recommendation.

        NEW FEATURE (Section 1.3): Reflection step

        The LLM reviews its recommendation and identifies:
        - Missing factors
        - Potential improvements
        - Whether revision is needed

        Args:
            conversation: Conversation history
            recommendation: The recommendation to reflect on
            tool_results: Results from tools

        Returns:
            Reflection analysis
        """
        logger.info("LLM reflecting on recommendation")

        reflection_prompt = f"""REFLECTION STEP: Review your recommendation and be self-critical.

Your recommendation was:
{json.dumps(recommendation, indent=2)}

Tools called:
{json.dumps(list(tool_results.keys()), indent=2)}

Please reflect on your recommendation:

1. Are you missing any important factors?
   - Did you forget to check something?
   - Are there edge cases you didn't consider?

2. How could this recommendation be improved?
   - What additional data would help?
   - Are there better alternatives?

3. How confident are you REALLY?
   - What creates uncertainty?
   - What could go wrong?

4. Should you revise your recommendation?

Respond in this format:
{{
    "reviewed_recommendation": "Summary of what you recommended",
    "missing_factors": ["factor1", "factor2"],
    "improvements": ["improvement1", "improvement2"],
    "confidence_after_reflection": "high|medium|low",
    "should_revise": true/false,
    "revision_reasoning": "Why revision is needed (if should_revise=true)",
    "uncertainty_factors": [
        {{
            "factor": "traffic unpredictable",
            "impact": "medium",
            "mitigation": "Add 10 min buffer"
        }}
    ],
    "alternative_if_wrong": {{
        "route_type": "metro",
        "trigger_condition": "if bike route has issues",
        "reasoning": "Metro is reliable backup"
    }}
}}"""

        # Build prompt
        messages_text = "\n\n".join(
            [f"{msg['role'].upper()}: {msg['content']}" for msg in conversation]
        )

        prompt = f"{messages_text}\n\n{reflection_prompt}"

        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.4,  # Slightly higher for self-criticism
                "num_predict": 1500,
            },
            "format": "json",
        }

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                reflection = json.loads(data.get("response", "{}"))

                logger.info(
                    f"Reflection complete. Should revise: {reflection.get('should_revise', False)}"
                )

                return reflection

        except Exception as e:
            logger.error(f"Error in reflection: {e}")
            return {
                "error": str(e),
                "should_revise": False,
            }

    # Tool implementations
    async def get_weather(self, location: str | None = None) -> dict[str, Any]:
        """Tool: Fetch current weather conditions and commute analysis.

        Args:
            location: Location to get weather for

        Returns:
            Weather data with impact analysis for different transportation modes
        """
        location = location or _trip_endpoints()[0]
        logger.info(f"Tool called: get_weather({location})")

        from src.services.mapping import mapping_client
        from src.services.weather import weather_client

        try:
            # Geocode location
            coords = await mapping_client.geocode(location)
            if not coords:
                return {"error": f"Could not geocode location: {location}"}

            lat, lon = coords

            # Get commute weather analysis (assumes ~45 min commute)
            analysis = await weather_client.get_commute_weather_analysis(
                lat=lat,
                lon=lon,
                commute_duration_minutes=45,
            )

            return {
                "location": location,
                "temperature_f": analysis.get("temperature_f", 0),
                "feels_like_f": analysis.get("feels_like_f", 0),
                "condition": analysis.get("current_condition", "unknown"),
                "description": analysis.get("description", ""),
                "precipitation_probability": analysis.get("precipitation_probability", 0),
                "wind_speed_mph": analysis.get("wind_speed_mph", 0),
                "humidity_percent": analysis.get("humidity_percent", 0),
                "bike_impact": analysis.get("bike_impact", {}),
                "walk_impact": analysis.get("walk_impact", {}),
                "metro_impact": analysis.get("metro_impact", {}),
                "recommendation": analysis.get("recommendation", ""),
                "weather_penalty": analysis.get("weather_penalty", 1.0),
            }

        except Exception as e:
            logger.error(f"Error getting weather: {e}")
            return {
                "error": str(e),
                "recommendation": "Weather data unavailable - proceed with normal routing",
            }

    async def get_transit_delays(self) -> dict[str, Any]:
        """Tool: Check WMATA service status and delays."""
        logger.info("Tool called: get_transit_delays")

        # Import here to avoid circular dependency
        from src.services.wmata_helpers import arlington_reston_helper

        try:
            delays = await arlington_reston_helper.check_delays_for_commute()
            return {
                "has_delays": delays.get("has_delays", False),
                "message": delays.get("message", ""),
                "impact": delays.get("impact", "none"),
                "incident_count": delays.get("incident_count", 0),
            }
        except Exception as e:
            logger.error(f"Error fetching WMATA delays: {e}")
            # Fallback to mock data
            return {
                "has_delays": False,
                "message": "Could not fetch real-time data",
                "impact": "unknown",
            }

    async def get_route_option(self, mode: str) -> dict[str, Any]:
        """
        Tool: Get detailed information for a specific route type.

        Args:
            mode: Route type (metro, drive, bike, bike_metro, etc.)
        """
        logger.info(f"Tool called: get_route_option({mode})")

        origin, destination = _trip_endpoints()

        try:
            if mode == "drive":
                data = await self.get_driving_route(origin, destination)
                if "error" not in data:
                    traffic_mins = data.get("duration_in_traffic_minutes") or data.get(
                        "duration_minutes", 30
                    )
                    return {
                        "mode": "drive",
                        "duration_minutes": round(traffic_mins),
                        "cost_usd": 5.00,
                        "segments": [
                            {
                                "type": "drive",
                                "duration_minutes": round(traffic_mins),
                                "distance_miles": data.get("distance_miles", 18),
                                "traffic": data.get("traffic_status", "unknown"),
                            }
                        ],
                        "reliability": "medium",
                        "weather_dependent": False,
                    }

            elif mode == "bike":
                data = await self.get_bike_route(origin, destination)
                if "error" not in data:
                    return {
                        "mode": "bike",
                        "duration_minutes": round(data.get("duration_minutes", 45)),
                        "cost_usd": 0.00,
                        "segments": [
                            {
                                "type": "bike",
                                "duration_minutes": round(data.get("duration_minutes", 45)),
                                "distance_miles": data.get("distance_miles", 10),
                            }
                        ],
                        "reliability": "medium",
                        "weather_dependent": True,
                    }

            elif mode == "metro":
                delays = await self.get_transit_delays()
                extra = 5 if delays.get("has_delays") else 0
                return {
                    "mode": "metro",
                    "duration_minutes": 45 + extra,
                    "cost_usd": 6.50,
                    "segments": [
                        {"type": "walk", "duration_minutes": 10, "description": "Walk to station"},
                        {
                            "type": "metro",
                            "line": "Silver",
                            "duration_minutes": 35 + extra,
                            "wait_minutes": 5,
                        },
                    ],
                    "reliability": "high" if not delays.get("has_delays") else "medium",
                    "weather_dependent": False,
                    "has_delays": delays.get("has_delays", False),
                    "delay_message": delays.get("message", ""),
                }

            elif mode in ("bike_metro", "hybrid"):
                bike_data = await self.get_bike_route(origin, "Rosslyn, VA")
                bike_mins = (
                    round(bike_data.get("duration_minutes", 8)) if "error" not in bike_data else 8
                )
                return {
                    "mode": "bike+metro",
                    "duration_minutes": bike_mins + 32,
                    "cost_usd": 6.00,
                    "segments": [
                        {
                            "type": "bike",
                            "duration_minutes": bike_mins,
                            "distance_miles": bike_data.get("distance_miles", 2.0),
                        },
                        {"type": "metro", "line": "Silver", "duration_minutes": 32},
                    ],
                    "reliability": "medium",
                    "weather_dependent": True,
                }

        except Exception as e:
            logger.warning(f"get_route_option({mode}) API call failed: {e}, using defaults")

        # Fallback defaults when API is unavailable
        fallback = {
            "metro": {
                "mode": "metro",
                "duration_minutes": 45,
                "cost_usd": 6.50,
                "reliability": "high",
                "weather_dependent": False,
            },
            "drive": {
                "mode": "drive",
                "duration_minutes": 30,
                "cost_usd": 5.00,
                "reliability": "medium",
                "weather_dependent": False,
            },
            "bike": {
                "mode": "bike",
                "duration_minutes": 45,
                "cost_usd": 0.00,
                "reliability": "medium",
                "weather_dependent": True,
            },
            "bike_metro": {
                "mode": "bike+metro",
                "duration_minutes": 40,
                "cost_usd": 6.00,
                "reliability": "medium",
                "weather_dependent": True,
            },
            "hybrid": {
                "mode": "bike+metro",
                "duration_minutes": 40,
                "cost_usd": 6.00,
                "reliability": "medium",
                "weather_dependent": True,
            },
        }
        return fallback.get(mode, {})

    async def get_traffic_data(self) -> dict[str, Any]:
        """Tool: Get current traffic conditions for the commute corridor."""
        logger.info("Tool called: get_traffic_data")

        from src.services.mapping import TravelMode, mapping_client

        origin, destination = _trip_endpoints()

        try:
            origin_coords = await mapping_client.geocode(origin)
            dest_coords = await mapping_client.geocode(destination)

            if not origin_coords or not dest_coords:
                raise ValueError("Could not geocode addresses for traffic lookup")

            route = await mapping_client.get_directions(
                origin=origin_coords,
                destination=dest_coords,
                mode=TravelMode.DRIVING,
            )

            normal_mins = route.get("duration_minutes", 30)
            traffic_mins = route.get("duration_in_traffic_minutes") or normal_mins
            delay = max(0, traffic_mins - normal_mins)

            if delay > 15:
                status = "heavy"
            elif delay > 5:
                status = "moderate"
            else:
                status = "light"

            return {
                "commute_corridor": {
                    "status": status,
                    "normal_duration_minutes": round(normal_mins),
                    "current_duration_minutes": round(traffic_mins),
                    "delay_minutes": round(delay),
                    "distance_miles": round(route.get("distance_miles", 0), 1),
                }
            }

        except (httpx.HTTPError, ValueError) as e:
            logger.warning(f"Traffic API unavailable: {e}, returning defaults")
            return {
                "commute_corridor": {
                    "status": "unknown",
                    "normal_duration_minutes": 30,
                    "current_duration_minutes": 30,
                    "delay_minutes": 0,
                }
            }

    async def get_trip_metro_status(self) -> dict[str, Any]:
        """Tool: Metro service status for the lines on THIS trip.

        Plans the trip with the line network, then reports incidents on the lines it uses and the
        next trains at the boarding station. Silence from the predictions feed is reported as
        "no_predictions" (it is normal outside service hours) and never as a delay.
        """
        logger.info("Tool called: get_trip_metro_status")

        from src.services.line_network import LINE_NAMES, get_network
        from src.services.mapping import mapping_client
        from src.services.trip_incidents import trip_incidents
        from src.services.wmata import wmata_client

        origin, destination = _trip_endpoints()
        try:
            o = await mapping_client.geocode(origin)
            d = await mapping_client.geocode(destination)
            net = get_network()
            plan = net.plan_trip(o, d) if o and d else None
            if not plan:
                return {"status": "unknown", "error": "No metro route found for this trip"}

            lines = list(dict.fromkeys(plan["lines"]))
            incidents, elsewhere = await trip_incidents(plan, net, wmata_client)

            board = plan["board_station"]
            trains = []
            try:
                station_code = net.code_for(board, plan["lines"][0])
                found = await wmata_client.get_next_trains_for_line(
                    station_code, plan["lines"][0], limit=3
                )
                trains = [
                    {"destination": t.get("DestinationName"), "minutes": t.get("Min")}
                    for t in found
                ]
            except Exception as e:  # predictions are best-effort
                logger.warning(f"Could not get predictions at {board}: {e}")

            if incidents:
                status = "delays"
            elif elsewhere or trains:
                status = "normal"  # alerts exist, but none touch this trip
            else:
                status = "no_predictions"
            return {
                "status": status,
                "lines_on_trip": [LINE_NAMES[c] for c in lines],
                "board_station": board,
                "alight_station": plan["alight_station"],
                "transfer_station": plan["transfer_station"],
                "has_delays": status == "delays",
                "impact": "moderate" if incidents else "none",
                "message": (
                    f"{len(incidents)} alert(s) on your route"
                    if incidents
                    else "No alerts on your route"
                ),
                "incidents": incidents,
                "incidents_elsewhere": elsewhere,
                "next_trains": {board: trains},
                "note": "Only alerts naming stations on THIS trip (or that can't be placed) are in "
                "'incidents'; 'incidents_elsewhere' do not affect it. no_predictions means the feed returned no trains (common outside service "
                "hours); it does NOT mean the line is delayed or down.",
            }
        except Exception as e:
            logger.error(f"Error fetching metro status: {e}")
            return {"status": "unknown", "error": str(e)}

    async def get_silver_line_status(self) -> dict[str, Any]:
        """Deprecated alias kept for prompts that still name it; reports the trip's own lines."""
        return await self.get_trip_metro_status()

    async def get_next_metro_trains(self, station: str = "Pentagon City") -> dict[str, Any]:
        """
        Tool: Get next Metro trains from a specific station.

        Args:
            station: Station name (Pentagon City or Rosslyn)

        Returns:
            Next train information
        """
        logger.info(f"Tool called: get_next_metro_trains(station={station})")

        from src.services.wmata_helpers import arlington_reston_helper

        try:
            next_train = await arlington_reston_helper.get_next_departure_time(station)
            return {
                "station": next_train.get("station", station),
                "destination": next_train.get("destination", ""),
                "minutes": next_train.get("minutes", ""),
                "cars": next_train.get("cars", ""),
                "recommendation": next_train.get("recommendation", ""),
            }
        except Exception as e:
            logger.error(f"Error fetching next trains: {e}")
            return {
                "station": station,
                "error": str(e),
            }

    async def check_metro_delays(self) -> dict[str, Any]:
        """
        Tool: Check for Metro delays affecting the commute.

        Returns specific information about delays on Silver Line.
        """
        logger.info("Tool called: check_metro_delays")

        # This is the same as get_transit_delays but with clearer naming
        return await self.get_transit_delays()

    async def get_bike_route(
        self,
        origin: str | None = None,
        destination: str | None = None,
    ) -> dict[str, Any]:
        """
        Tool: Get cycling route using personal bike.

        Args:
            origin: Starting location
            destination: Ending location

        Returns:
            Bike route with duration, distance, and alternatives
        """
        trip_origin, trip_destination = _trip_endpoints()
        origin = origin or trip_origin
        destination = destination or trip_destination
        logger.info(f"Tool called: get_bike_route({origin} -> {destination})")

        from src.services.mapping import TravelMode, mapping_client

        try:
            # Geocode addresses
            origin_coords = await mapping_client.geocode(origin)
            dest_coords = await mapping_client.geocode(destination)

            if not origin_coords or not dest_coords:
                return {"error": "Could not geocode one or both addresses"}

            # Get bike route
            route = await mapping_client.get_directions(
                origin=origin_coords,
                destination=dest_coords,
                mode=TravelMode.BICYCLING,
            )

            return {
                "mode": "bike",
                "duration_minutes": round(route.get("duration_minutes", 0), 1),
                "distance_miles": round(route.get("distance_miles", 0), 2),
                "alternatives": route.get("alternatives", []),
                "has_alternatives": len(route.get("alternatives", [])) > 0,
            }

        except Exception as e:
            logger.error(f"Error getting bike route: {e}")
            return {"error": str(e)}

    async def get_driving_route(
        self,
        origin: str | None = None,
        destination: str | None = None,
        departure_time: datetime | None = None,
    ) -> dict[str, Any]:
        """
        Tool: Get driving route with real-time traffic.

        Args:
            origin: Starting location
            destination: Ending location
            departure_time: When to depart (for traffic prediction)

        Returns:
            Driving route with traffic-adjusted duration and congestion info
        """
        trip_origin, trip_destination = _trip_endpoints()
        origin = origin or trip_origin
        destination = destination or trip_destination
        logger.info(f"Tool called: get_driving_route({origin} -> {destination})")

        from src.services.mapping import TravelMode, mapping_client

        try:
            # Geocode addresses
            origin_coords = await mapping_client.geocode(origin)
            dest_coords = await mapping_client.geocode(destination)

            if not origin_coords or not dest_coords:
                return {"error": "Could not geocode one or both addresses"}

            # Get driving route
            route = await mapping_client.get_directions(
                origin=origin_coords,
                destination=dest_coords,
                mode=TravelMode.DRIVING,
                departure_time=departure_time.isoformat() if departure_time else None,
            )

            traffic = route.get("traffic", {})

            return {
                "mode": "drive",
                "duration_minutes": round(route.get("duration_minutes", 0), 1),
                "duration_in_traffic_minutes": round(route.get("duration_in_traffic_minutes", 0), 1)
                if route.get("duration_in_traffic_minutes")
                else None,
                "distance_miles": round(route.get("distance_miles", 0), 2),
                "traffic_status": traffic.get("status", "unknown") if traffic else "unknown",
                "traffic_details": traffic.get("details", {}) if traffic else {},
                "alternatives": route.get("alternatives", []),
            }

        except Exception as e:
            logger.error(f"Error getting driving route: {e}")
            return {"error": str(e)}

    async def get_walking_route(
        self,
        origin: str | None = None,
        destination: str | None = None,
    ) -> dict[str, Any]:
        """
        Tool: Get walking route with custom speed adjustment.

        Uses user's custom walking speed (14-17 min/mile) instead of default.

        Args:
            origin: Starting location
            destination: Ending location

        Returns:
            Walking route with adjusted duration based on user's speed
        """
        trip_origin, trip_destination = _trip_endpoints()
        origin = origin or trip_origin
        destination = destination or trip_destination
        logger.info(f"Tool called: get_walking_route({origin} -> {destination})")

        from src.services.mapping import TravelMode, mapping_client

        try:
            # Geocode addresses
            origin_coords = await mapping_client.geocode(origin)
            dest_coords = await mapping_client.geocode(destination)

            if not origin_coords or not dest_coords:
                return {"error": "Could not geocode one or both addresses"}

            # Get walking route
            route = await mapping_client.get_directions(
                origin=origin_coords,
                destination=dest_coords,
                mode=TravelMode.WALKING,
            )

            return {
                "mode": "walk",
                "duration_minutes": round(route.get("duration_minutes", 0), 1),
                "distance_miles": round(route.get("distance_miles", 0), 2),
                "speed_adjusted": route.get("walking_speed_adjusted", False),
                "original_duration": round(route.get("original_duration_minutes", 0), 1)
                if route.get("original_duration_minutes")
                else None,
            }

        except Exception as e:
            logger.error(f"Error getting walking route: {e}")
            return {"error": str(e)}

    async def health_check(self) -> bool:
        """Check if the LLM service is available."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                return response.status_code == 200
        except Exception as e:
            logger.warning(f"LLM health check failed: {e}")
            return False


# Global agentic LLM instance
agentic_llm = AgenticLLM()
