"""Agentic LLM-powered route optimization engine."""

import logging
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from src.config import settings
from src.routing.choice_model import load_weights, log_decision
from src.routing.scoring import Candidate, Context, choose
from src.services.llm_agent import agentic_llm
from src.services.training import TrainingContext, current_context
from src.utils.fallback_chain import FallbackChain

logger = logging.getLogger(__name__)


class UnknownPlaceError(ValueError):
    """A place that can't be located, reported to the caller instead of guessing a route."""


class RouteOptimizer:
    """
    Intelligent route optimizer powered by agentic LLM.

    The LLM agent:
    1. Analyzes the routing task
    2. Decides which data it needs (weather, delays, traffic)
    3. Calls appropriate tools to gather information
    4. Evaluates route options
    5. Recommends best route with reasoning

    This is a truly agentic approach where the LLM has agency to
    gather the information it needs rather than being fed everything upfront.
    """

    def __init__(self, engine: str | None = None):
        self.llm = agentic_llm
        # "scored": deterministic cost model decides, LLM agent is the next fallback.
        # "llm": the agentic LLM decides first (the original behaviour).
        self.engine = engine or settings.decision_engine

    async def get_optimal_route(
        self,
        origin: str,
        destination: str,
        departure_time: datetime | None = None,
        preferences: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Get the optimal route using fallback chain pattern.

        Fallback chain:
        1. Agentic LLM route (intelligent tool-using agent)
        2. Heuristic route (rule-based approach with weather/delays)
        3. Default metro route (always works)

        This ensures graceful degradation - if the LLM fails,
        we fall back to simpler but reliable methods.

        Args:
            origin: Starting location
            destination: Destination location
            departure_time: When to depart (defaults to now)
            preferences: User routing preferences

        Returns:
            Dict with recommended route and LLM reasoning
        """
        logger.info(f"Computing optimal route: {origin} -> {destination}")

        # Use current time if not specified
        departure = departure_time or datetime.now(tz=ZoneInfo("America/New_York"))

        # Demo mode is offline: no LLM, and no template fallbacks that would invent a route.
        if settings.demo_mode:
            return await self._demo_route(origin, destination, departure, preferences)

        # Create fallback chain
        fallbacks = []
        if self.engine == "scored":
            fallbacks.append(
                (
                    lambda: self._scored_route(origin, destination, departure, preferences),
                    "Scored route (deterministic cost model)",
                )
            )
        fallback_chain = FallbackChain(
            name="route_optimization",
            fallbacks=[
                *fallbacks,
                (
                    lambda: self._agentic_llm_route(origin, destination, departure),
                    "Agentic LLM route (intelligent analysis)",
                ),
                (
                    lambda: self._heuristic_route(origin, destination, departure, preferences),
                    "Heuristic route (rule-based)",
                ),
                (
                    lambda: self._default_metro_route(origin, destination),
                    "Default metro route (fallback)",
                ),
            ],
        )

        # Execute the fallback chain
        result = await fallback_chain.execute()

        # Add metadata about which method was used
        result["generated_at"] = datetime.now(tz=ZoneInfo("America/New_York")).isoformat()

        return result

    async def _demo_route(
        self,
        origin: str,
        destination: str,
        departure: datetime,
        preferences: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Demo mode: the scoring model only, and a clear error for places it doesn't know."""
        from src.services.mapping import mapping_client

        for place in (origin, destination):
            if await mapping_client.geocode(place) is None:
                raise UnknownPlaceError(
                    f"The demo doesn't know '{place}'. "
                    "Use a Metro station or one of the built-in landmarks."
                )

        result = await self._scored_route(origin, destination, departure, preferences)
        result["generated_at"] = datetime.now(tz=ZoneInfo("America/New_York")).isoformat()
        return result

    async def recommend_departure_time(
        self,
        origin: str,
        destination: str,
        desired_arrival: str,
    ) -> dict[str, Any]:
        """
        Use LLM to recommend when to leave to arrive by desired time.

        This is useful for evening commute - "when should I leave work to get home?"

        Args:
            origin: Starting location (e.g., work)
            destination: Destination (e.g., home)
            desired_arrival: Target arrival time (e.g., "18:00")

        Returns:
            Dict with recommended departure time and reasoning
        """
        logger.info(f"Computing departure time to arrive by {desired_arrival}")

        from src.services.database import get_recent_route_history

        history_rows = await get_recent_route_history(limit=20)
        historical_data = [
            {
                "route_type": row.route_type,
                "duration_actual": row.duration_actual,
                "duration_predicted": row.duration_predicted,
                "weather": row.weather_condition,
                "date": row.date.isoformat(),
            }
            for row in history_rows
            if row.duration_actual is not None
        ]

        recommendation = await self.llm.recommend_departure_time(
            origin=origin,
            destination=destination,
            desired_arrival_time=desired_arrival,
            historical_data=historical_data,
        )

        return recommendation

    async def _get_route_details(
        self,
        route_type: str,
        origin: str,
        destination: str,
    ) -> dict[str, Any]:
        """
        Get detailed route information based on route type.

        This is called after the LLM has recommended a route type.

        Args:
            route_type: Type of route (metro, drive, bike, bike_metro, etc.)
            origin: Starting location
            destination: Ending location

        Returns:
            Detailed route information
        """
        from src.services.mapping import TravelMode, mapping_client

        try:
            if route_type == "drive":
                route = await mapping_client.get_directions(origin, destination, TravelMode.DRIVING)
                duration = round(
                    route.get("duration_in_traffic_minutes") or route.get("duration_minutes", 30)
                )
                return {
                    "free_flow_minutes": route.get("duration_minutes"),
                    "id": "drive_live",
                    "name": "Drive",
                    "mode": "drive",
                    "duration_minutes": duration,
                    "segments": [
                        {
                            "mode": "drive",
                            "duration_minutes": duration,
                            "distance_miles": round(route.get("distance_miles", 0), 1),
                            "description": f"Drive from {route.get('start_address') or origin} to {route.get('end_address') or destination}",
                        }
                    ],
                    # Fuel and wear at ~$0.35/mile; excludes tolls and parking
                    "cost_usd": round(route.get("distance_miles", 0) * 0.35, 2),
                    "cost_estimated": True,
                    "reliability": "medium",
                }
            elif route_type == "bike":
                route = await mapping_client.get_directions(
                    origin, destination, TravelMode.BICYCLING
                )
                duration = round(route.get("duration_minutes", 45))
                return {
                    "id": "bike_live",
                    "name": "Bike",
                    "mode": "bike",
                    "duration_minutes": duration,
                    "segments": [
                        {
                            "mode": "bike",
                            "duration_minutes": duration,
                            "distance_miles": round(route.get("distance_miles", 0), 1),
                            "description": f"Bike from {origin} to {destination}",
                        }
                    ],
                    "cost_usd": 0.00,
                    "reliability": "medium",
                    "weather_dependent": True,
                }
        except Exception as e:
            logger.warning(f"Mapping API unavailable for {route_type} route ({e}), using template")

        if route_type in ("metro", "bike_metro", "hybrid"):
            computed = await self._build_metro_route(route_type, origin, destination)
            if computed is not None:
                return computed

        route_templates = {
            "metro": {
                "id": "metro_silver",
                "name": "Metro Silver Line",
                "mode": "metro",
                "duration_minutes": 45,
                "segments": [
                    {
                        "mode": "walk",
                        "duration_minutes": 10,
                        "distance_miles": 0.5,
                        "description": "Walk to Pentagon City Metro",
                    },
                    {
                        "mode": "metro",
                        "line": "Silver Line",
                        "duration_minutes": 35,
                        "from_station": "Pentagon City",
                        "to_station": "Wiehle-Reston East",
                        "next_departure_minutes": 5,
                    },
                ],
                "cost_usd": 6.50,
                "reliability": "high",
            },
            "drive": {
                "id": "drive_66",
                "name": "Drive via I-66",
                "mode": "drive",
                "duration_minutes": 30,
                "segments": [
                    {
                        "mode": "drive",
                        "duration_minutes": 30,
                        "distance_miles": 18,
                        "description": "Drive via I-66 West",
                        "traffic_level": "moderate",
                    },
                ],
                "cost_usd": 5.00,
                "reliability": "medium",
            },
            "bike_metro": {
                "id": "bike_metro_hybrid",
                "name": "Bike + Metro",
                "mode": "hybrid",
                "duration_minutes": 40,
                "segments": [
                    {
                        "mode": "bike",
                        "duration_minutes": 8,
                        "distance_miles": 2.0,
                        "description": "Bike to Rosslyn Metro",
                    },
                    {
                        "mode": "metro",
                        "line": "Silver Line",
                        "duration_minutes": 32,
                        "from_station": "Rosslyn",
                        "to_station": "Wiehle-Reston East",
                        "next_departure_minutes": 4,
                    },
                ],
                "cost_usd": 6.00,
                "reliability": "medium",
                "weather_dependent": True,
            },
            "hybrid": {  # Alias for bike_metro
                "id": "bike_metro_hybrid",
                "name": "Bike + Metro",
                "mode": "hybrid",
                "duration_minutes": 40,
                "segments": [
                    {
                        "mode": "bike",
                        "duration_minutes": 8,
                        "distance_miles": 2.0,
                        "description": "Bike to Rosslyn Metro",
                    },
                    {
                        "mode": "metro",
                        "line": "Silver Line",
                        "duration_minutes": 32,
                        "from_station": "Rosslyn",
                        "to_station": "Wiehle-Reston East",
                        "next_departure_minutes": 4,
                    },
                ],
                "cost_usd": 6.00,
                "reliability": "medium",
                "weather_dependent": True,
            },
        }

        # Return the appropriate route template
        template = route_templates.get(route_type, route_templates["metro"])
        # A fixed example, NOT computed for this origin/destination; clients should say so.
        return {**template, "is_template": True}

    async def _build_metro_route(
        self,
        route_type: str,
        origin: str,
        destination: str,
    ) -> dict[str, Any] | None:
        """Build a real metro route for this origin/destination, or None if it cannot be computed.

        Geocodes both ends, picks the best pair of nearby stations and a valid direct or
        one-transfer line plan from the WMATA-derived LineNetwork, then refines the rail time
        and fare with WMATA's station-to-station API when available (estimates otherwise).
        """
        from src.services.line_network import LINE_NAMES, get_network
        from src.services.mapping import mapping_client

        try:
            o = await mapping_client.geocode(origin)
            d = await mapping_client.geocode(destination)
        except Exception as e:
            logger.warning(f"Geocoding failed ({e}); cannot build a computed metro route")
            return None
        if not o or not d:
            logger.warning(
                "Could not geocode origin/destination; cannot build a computed metro route"
            )
            return None

        net = get_network()
        use_bike = route_type in ("bike_metro", "hybrid")
        plan = net.plan_trip(o, d, access="bike" if use_bike else "walk")
        if plan is None:
            logger.warning("No connected station pair near origin and destination")
            return None

        ride_minutes, fare, refined = plan["estimated_ride_minutes"], None, False
        try:
            from src.services.wmata import wmata_client

            code_a = net.code_for(plan["board_station"], plan["lines"][0])
            code_b = net.code_for(plan["alight_station"], plan["lines"][-1])
            info = (await wmata_client.get_station_to_station_info(code_a, code_b)).get(
                "StationToStationInfos", []
            )
            if info and info[0].get("RailTime"):
                ride_minutes, refined = round(info[0]["RailTime"]), True
                fare = (info[0].get("RailFare") or {}).get("PeakTime")
        except Exception as e:
            logger.info(f"WMATA rail time unavailable ({e}); using estimate")

        access_minutes, egress_minutes = (
            plan["estimated_access_minutes"],
            plan["estimated_egress_minutes"],
        )
        verb = {"walk": "Walk", "bike": "Bike", "drive_or_bus": "Drive, rideshare or bus"}
        segments: list[dict[str, Any]] = [
            {
                "mode": "drive" if plan["access_mode"] == "drive_or_bus" else plan["access_mode"],
                "duration_minutes": access_minutes,
                "distance_miles": plan["access_miles"],
                "description": f"{verb[plan['access_mode']]} to {plan['board_station']} Metro",
            }
        ]
        stops = [plan["board_station"], plan["transfer_station"], plan["alight_station"]]
        stops = [x for x in stops if x]
        for line, frm, to in zip(plan["lines"], stops, stops[1:], strict=False):
            segments.append(
                {
                    "mode": "metro",
                    "line": f"{LINE_NAMES[line]} Line",
                    "line_code": line,
                    "from_station": frm,
                    "to_station": to,
                }
            )
        # Split the total rail time across legs in proportion to their length (last leg takes the remainder).
        leg_miles = plan["ride_leg_miles"]
        rail = segments[1 : 1 + len(leg_miles)]
        remaining = ride_minutes
        for i, seg in enumerate(rail):
            share = (
                remaining
                if i == len(rail) - 1
                else round(ride_minutes * leg_miles[i] / (sum(leg_miles) or 1))
            )
            seg["duration_minutes"] = share
            remaining -= share
        segments.append(
            {
                "mode": "drive" if plan["egress_mode"] == "drive_or_bus" else plan["egress_mode"],
                "duration_minutes": egress_minutes,
                "distance_miles": plan["egress_miles"],
                "description": f"{verb[plan['egress_mode']]} from {plan['alight_station']} Metro",
            }
        )
        names = " → ".join(f"{LINE_NAMES[x]}" for x in plan["lines"])
        return {
            "id": "metro_live" if not use_bike else "bike_metro_live",
            "name": f"{'Bike + ' if use_bike else ''}Metro {names} Line",
            "mode": "hybrid" if use_bike else "metro",
            "duration_minutes": access_minutes + ride_minutes + egress_minutes,
            "segments": segments,
            "transfer_station": plan["transfer_station"],
            "metro_plan": {
                "board_station": plan["board_station"],
                "alight_station": plan["alight_station"],
                "lines": list(plan["lines"]),
                "transfer_station": plan["transfer_station"],
            },
            "cost_usd": round(float(fare), 2) if fare else 6.50,
            "cost_estimated": not fare,
            "reliability": "high" if not use_bike else "medium",
            "rail_time_source": "wmata" if refined else "estimate",
            "is_template": False,
            **({"weather_dependent": True} if use_bike else {}),
        }

    @staticmethod
    def _apply_metro_plan(rec: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
        """The LLM recommendation with its metro claims replaced by the computed plan.

        Whatever the model said about stations and lines is kept under `llm_original_metro` when it
        differs, so nothing is lost, but the visible fields match the route the user is shown.
        """
        from src.services.line_network import describe_plan

        fields = ("board_station", "lines", "transfer_station", "alight_station", "specific_route")
        original = {k: rec.get(k) for k in fields if rec.get(k)}
        out = {
            **rec,
            **plan,
            "specific_route": describe_plan(plan),
            "metro_plan_source": "computed",
        }
        if original and any(original.get(k) != out.get(k) for k in original):
            out["llm_original_metro"] = original
        return out

    async def _get_weather_data(self, coords: tuple[float, float] | None = None) -> dict[str, Any]:
        """Fetch current weather conditions (for `coords` if given, else central DC)."""
        from src.services.weather import weather_client

        lat, lon = coords or (38.9072, -77.0369)
        try:
            analysis = await weather_client.get_commute_weather_analysis(lat, lon)
            return {
                "temperature_f": analysis.get("temperature_f", 65),
                "condition": analysis.get("current_condition", "clear"),
                "precipitation_probability": analysis.get("precipitation_probability", 0),
                "wind_speed_mph": analysis.get("wind_speed_mph", 5),
                "impact": analysis.get("recommendation", "Normal conditions"),
            }
        except Exception as e:
            logger.warning(f"Weather API unavailable: {e}, using defaults")
            return {
                "temperature_f": 65,
                "condition": "unknown",
                "precipitation_probability": 0,
                "wind_speed_mph": 5,
                "impact": "Weather unavailable",
            }

    async def _get_transit_disruptions(self) -> list[dict[str, Any]]:
        """Fetch current transit disruptions."""
        from src.services.wmata import wmata_client

        try:
            incidents_data = await wmata_client.get_rail_incidents()
            incidents = incidents_data.get("Incidents", [])
            return [
                {
                    "description": inc.get("Description", ""),
                    "lines": inc.get("LinesAffected", ""),
                    "type": inc.get("IncidentType", ""),
                }
                for inc in incidents
            ]
        except Exception as e:
            logger.warning(f"WMATA incidents API unavailable: {e}")
            return []

    # Modes the scored engine considers; each is built by _get_route_details.
    _SCORED_MODES = ("metro", "drive", "bike", "bike_metro")

    @staticmethod
    def _candidate_from_route(
        mode: str, route: dict[str, Any], incidents_on_route: int = 0
    ) -> Candidate:
        """Scoring features of a computed route."""
        segments = route.get("segments", [])
        minutes_by = {"walk": 0.0, "bike": 0.0}
        for seg in segments:
            if seg.get("mode") in minutes_by:
                minutes_by[seg["mode"]] += float(seg.get("duration_minutes") or 0)
        legs = sum(1 for seg in segments if seg.get("mode") == "metro")
        return Candidate(
            mode=mode,
            minutes=float(route["duration_minutes"]),
            cost_usd=float(route.get("cost_usd") or 0),
            transfers=max(0, legs - 1),
            outdoor_minutes=minutes_by["walk"] + minutes_by["bike"],
            bike_minutes=minutes_by["bike"],
            free_flow_minutes=route.get("free_flow_minutes"),
            incidents_on_route=incidents_on_route,
        )

    @staticmethod
    def _retime_for_pace(route: dict[str, Any], mph: float) -> dict[str, Any]:
        """A copy of `route` with its riding segments re-timed at the rider's own pace.

        Only segments that have a distance are changed; the mapping API's generic time is kept
        on the segment as `generic_minutes`.
        """
        out = {**route, "segments": [dict(s) for s in route.get("segments", [])]}
        delta = 0
        for seg in out["segments"]:
            miles = seg.get("distance_miles") or 0
            if seg.get("mode") == "bike" and miles > 0:
                new = max(1, round(miles / mph * 60))
                seg["generic_minutes"] = seg.get("duration_minutes")
                delta += new - (seg.get("duration_minutes") or 0)
                seg["duration_minutes"] = new
        if delta:
            out["duration_minutes"] = route["duration_minutes"] + delta
            out["personal_pace_mph"] = mph
        return out

    async def _scored_route(
        self,
        origin: str,
        destination: str,
        departure: datetime,
        preferences: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Level 0: build every candidate route, score them, pick the cheapest feasible one.

        No LLM. Candidates are the routes this optimizer already computes (real times, valid
        lines); the weights are priors, or your fitted weights if data/choice_weights.json exists.

        Raises:
            Exception: if fewer than one computed candidate is available (the next level runs).
        """
        import asyncio

        from src.services.mapping import mapping_client

        prefs = preferences or {}
        modes = [m for m in self._SCORED_MODES if settings.has_personal_bike or "bike" not in m]
        if prefs.get("avoid_metro"):
            modes = [m for m in modes if "metro" not in m]
        if not prefs.get("allow_driving", settings.allow_driving):
            modes = [m for m in modes if m != "drive"]
        routes = await asyncio.gather(
            *(self._get_route_details(m, origin, destination) for m in modes),
            return_exceptions=True,
        )
        computed = {
            m: r
            for m, r in zip(modes, routes, strict=True)
            if isinstance(r, dict) and not r.get("is_template") and r.get("duration_minutes")
        }
        if not computed:
            raise ValueError("No computed route available to score")

        # Your own riding pace and today's training context (local files; never leaves this machine)
        training = TrainingContext()
        if settings.use_training_context:
            try:
                training = current_context(
                    departure.date(), settings.strava_export_path, settings.training_plan_path
                )
            except Exception as e:  # missing or odd files must never block a recommendation
                logger.warning(f"Training context unavailable: {e}")
        if training.bike_speed_mph:
            computed = {
                m: self._retime_for_pace(r, training.bike_speed_mph) if "bike" in m else r
                for m, r in computed.items()
            }

        # Alerts that touch the metro trip's stations (not every alert on the line)
        incidents_on_route = 0
        plan = (computed.get("metro") or computed.get("bike_metro") or {}).get("metro_plan")
        if plan:
            try:
                from src.services.line_network import get_network
                from src.services.trip_incidents import trip_incidents
                from src.services.wmata import wmata_client

                relevant, _ = await trip_incidents(plan, get_network(), wmata_client)
                incidents_on_route = len(relevant)
            except Exception as e:
                logger.warning(f"Could not check alerts for the scored route: {e}")

        coords = None
        try:
            coords = await mapping_client.geocode(origin)
        except Exception as e:
            logger.info(f"Weather will use the default location ({e})")
        weather = await self._get_weather_data(coords)

        raw_prefs = prefs.get("preferred_modes") or settings.preferred_modes
        ctx = Context(
            condition=str(weather.get("condition", "clear")).lower(),
            precip_probability=float(weather.get("precipitation_probability") or 0),
            temperature_f=float(weather.get("temperature_f") or 65),
            wind_mph=float(weather.get("wind_speed_mph") or 0),
            slack_minutes=prefs.get("slack_minutes"),
            max_minutes=float(
                prefs.get("max_commute_minutes") or settings.max_commute_time_minutes
            ),
            preferred_modes=tuple(raw_prefs),
            # An explicit request value wins; else your training context, plus a nudge for "prefer_bike"
            bike_bonus_minutes=float(
                prefs.get("bike_bonus_minutes")
                or (training.bike_bonus_minutes + (15 if prefs.get("prefer_bike") else 0))
            ),
            # Fitted weights if they exist, else the priors with your preference strength
            betas=load_weights(settings.choice_weights_path)
            or {"pref_rank": settings.mode_preference_minutes},
        )
        candidates = [
            self._candidate_from_route(m, r, incidents_on_route if "metro" in m else 0)
            for m, r in computed.items()
        ]
        decision = choose(candidates, ctx)
        chosen_route = computed[decision.chosen.mode]
        if training.reasons:
            decision.explanation += " Training: " + "; ".join(training.reasons) + "."

        # Same safety net the LLM path uses: the pick must pass the guardrails
        from src.services.guardrails import guardrails

        check = guardrails.validate(
            {
                "route_type": "hybrid"
                if decision.chosen.mode == "bike_metro"
                else decision.chosen.mode
            },
            {"get_weather": weather},
        )

        decision_id = None
        try:
            decision_id = log_decision(
                decision,
                settings.choice_log_path,
                origin_hint=None,
                ts_departure=departure.isoformat(),
            )
        except Exception as e:  # logging must never break a recommendation
            logger.warning(f"Could not log the decision: {e}")

        return {
            "recommended_route": chosen_route,
            "decision": decision.as_dict(),
            "decision_id": decision_id,
            "reasoning": decision.explanation,
            "weather": weather,
            "incidents_on_route": incidents_on_route,
            "training": training.as_dict(),
            "method": "scored",
            "agentic": False,
            "guardrails": {
                "passed": check.passed,
                "violations": check.violations,
            },
        }

    async def _agentic_llm_route(
        self,
        origin: str,
        destination: str,
        departure: datetime,
    ) -> dict[str, Any]:
        """
        Level 1 Fallback: Agentic LLM route optimization.

        Uses the LLM agent to intelligently decide what data to gather
        and make routing decisions.

        Raises:
            Exception: If LLM is unavailable or fails
        """
        logger.info("Attempting agentic LLM route optimization")

        # Let the LLM agent decide how to find the best route
        llm_result = await self.llm.optimize_route(
            origin=origin,
            destination=destination,
            current_time=departure,
        )

        # Extract recommendation
        recommendation = llm_result if isinstance(llm_result, dict) else {}
        _inner = recommendation.get("recommendation")
        inner_rec = _inner if isinstance(_inner, dict) else {}
        _tool = recommendation.get("tool_results")
        agentic_tool_results = _tool if isinstance(_tool, dict) else {}

        # An agentic run that never reached a decision must not pass as an LLM recommendation:
        # raising hands the request to the next level of the fallback chain.
        if not inner_rec.get("route_type"):
            raise ValueError("Agentic LLM did not produce a recommendation")

        # Run guardrails — validate sanity and safety, get a corrected route type
        from src.services.guardrails import guardrails

        guardrail_result = guardrails.validate(inner_rec, agentic_tool_results)
        if not guardrail_result.passed:
            for violation in guardrail_result.violations:
                logger.warning("Guardrail violation: %s", violation)

        route_type = guardrail_result.safe_route_type
        route_details = await self._get_route_details(route_type, origin, destination)

        # The user sees the computed route, so the model's metro claims must agree with it
        metro_plan = route_details.get("metro_plan")
        corrected_metro = guardrail_result.corrected_metro
        if metro_plan:
            plan_issue = guardrails.reconcile_metro_plan(inner_rec, metro_plan)
            if plan_issue:
                logger.warning("Guardrail violation: %s", plan_issue)
                guardrail_result.violations.append(plan_issue)
                guardrail_result.passed = False
            inner_rec = self._apply_metro_plan(inner_rec, metro_plan)
            recommendation = {**recommendation, "recommendation": inner_rec}
            corrected_metro = metro_plan

        # The user sees the computed route; flag a model whose own time estimate is far off it
        duration_issue = guardrails.check_duration_against_route(
            inner_rec, route_details.get("duration_minutes")
        )
        violations = list(guardrail_result.violations)
        if duration_issue:
            logger.warning("Guardrail violation: %s", duration_issue)
            violations.append(duration_issue)

        return {
            "recommended_route": route_details,
            "llm_analysis": recommendation,
            "method": "agentic_llm",
            "agentic": True,
            "guardrails": {
                "passed": guardrail_result.passed and not duration_issue,
                "violations": violations,
                "corrected_metro": corrected_metro,
                "ungrounded_claims": guardrail_result.ungrounded_claims,
                "original_route_type": guardrail_result.original_route_type,
            },
        }

    async def _heuristic_route(
        self,
        origin: str,
        destination: str,
        departure: datetime,
        preferences: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """
        Level 2 Fallback: Heuristic rule-based routing.

        Uses simple rules to pick a route based on weather and delays:
        - If raining heavily: prefer metro
        - If delays on metro: prefer drive
        - Otherwise: prefer fastest route

        This doesn't require LLM but gathers real data.

        Raises:
            Exception: If weather/delay APIs fail
        """
        logger.info("Attempting heuristic route optimization")

        # Gather data
        weather = await self._get_weather_data()
        disruptions = await self._get_transit_disruptions()

        # Simple heuristic logic
        has_heavy_rain = weather.get("precipitation_probability", 0) > 70
        has_metro_delays = len(disruptions) > 0

        if has_heavy_rain and has_metro_delays:
            # Bad weather AND metro delays -> drive
            route_type = "drive"
            reasoning = "Heavy rain and metro delays detected - driving recommended"
        elif has_heavy_rain:
            # Bad weather but metro OK -> metro
            route_type = "metro"
            reasoning = "Heavy rain detected - metro recommended"
        elif has_metro_delays:
            # Metro delays but weather OK -> drive or bike
            route_type = "drive"
            reasoning = "Metro delays detected - driving recommended"
        else:
            # Everything OK -> use preference or default to metro
            route_type = "metro"
            reasoning = "Normal conditions - metro recommended"

        route_details = await self._get_route_details(route_type, origin, destination)

        return {
            "recommended_route": route_details,
            "heuristic_analysis": {
                "route_type": route_type,
                "reasoning": reasoning,
                "weather": weather,
                "disruptions_count": len(disruptions),
            },
            "method": "heuristic",
            "agentic": False,
        }

    async def _default_metro_route(
        self,
        origin: str,
        destination: str,
    ) -> dict[str, Any]:
        """
        Level 3 Fallback: Default metro route.

        Always returns the metro route without gathering any external data.
        This is the most reliable fallback as it doesn't depend on any APIs.

        Never raises exceptions.
        """
        logger.info("Using default metro route (final fallback)")

        route_details = await self._get_route_details("metro", origin, destination)

        return {
            "recommended_route": route_details,
            "method": "default_metro",
            "reasoning": "Default metro route used as fallback",
            "agentic": False,
        }


# Global optimizer instance
route_optimizer = RouteOptimizer()
