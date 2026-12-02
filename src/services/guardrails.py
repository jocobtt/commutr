"""Post-generation guardrails for LLM route recommendations.

Validates LLM output for sanity and safety before the recommendation
reaches the user. When a violation is detected the guardrail returns a
safe fallback route type rather than raising an exception, so the normal
response flow is never interrupted.

Checks performed:
- Route type is a known valid value
- Predicted duration is within a realistic range (5-300 minutes)
- Active/outdoor modes (bike, walk) are not recommended in severe weather
- Free-text route types ("hybrid (Metro preferred...)") are normalised to their leading valid type
- Claims in the reasoning (metro delayed/down, rain/snow) are checked against the tool data the
  agent actually collected; a decision resting on a disproved metro outage is reverted to metro
- Metro lines/stations named by the LLM are real and consistent (see line_network); when the
  boarding and alighting stations are known the guardrail also proposes a corrected route
"""

import logging
import re
from dataclasses import dataclass, field

from src.services.line_network import get_network

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_ROUTE_TYPES: frozenset[str] = frozenset(
    {"metro", "drive", "bike", "hybrid", "bike_metro", "walk"}
)

# Duration sanity bounds (minutes)
MIN_REALISTIC_DURATION: int = 5  # < 5 min is impossible for this commute
MAX_REALISTIC_DURATION: int = 300  # > 5 hours is almost certainly an LLM error

# Weather conditions that make outdoor/active modes unsafe.
# Key = normalised condition string, value = set of route types to reject.
_WEATHER_UNSAFE_MODES: dict[str, frozenset[str]] = {
    "storm": frozenset({"bike", "bike_metro", "walk"}),  # Thunderstorm: no exposure
    "snow": frozenset({"bike", "bike_metro"}),  # Snow: biking is hazardous
    "rain": frozenset({"bike", "bike_metro"}),  # Heavy rain: no biking
}

# Heavy-rain threshold (precipitation_probability %).
# Even when condition is not "rain", high precip probability triggers the rain check.
_HEAVY_RAIN_THRESHOLD: int = 70

# Safe fallback used when the LLM's choice is invalid or dangerous.
_DEFAULT_SAFE_ROUTE: str = "metro"


# --- grounding ---------------------------------------------------------------------------------
_METRO_WORDS = re.compile(
    r"\b(metro|rail|train|trains|silver|orange|blue|red|green|yellow)\b", re.I
)
_METRO_DOWN = re.compile(
    r"\b(delayed|delays?|suspended|suspension|shut ?down|out of service|not running|"
    r"no (?:scheduled )?trains|single[- ]track(?:ing)?|disrupt\w*|outage|unusable|failure)\b",
    re.I,
)
_NEGATED = re.compile(
    r"\b(no|without|not|n't|free of|minimal|zero)\b[^.;]{0,25}"
    r"\b(delay|disrupt|incident|outage|rain|snow|storm|precip)",
    re.I,
)
_WET_WEATHER = re.compile(
    r"\b(rain|raining|rainy|snow|snowing|storm|thunderstorm|sleet|icy)\b", re.I
)
_CLAIM_FIELDS = ("reasoning", "specific_route", "confidence_explanation")
_METRO_TOOLS = ("get_trip_metro_status", "get_metro_status", "get_silver_line_status")
_DELAY_TOOLS = ("get_transit_delays", "check_metro_delays")
_WET_CONDITIONS = frozenset({"rain", "snow", "storm"})
_WET_PRECIP_PCT = 40

# A model's duration estimate and the computed route may differ by this factor (or this many minutes)
_DURATION_RATIO = 2.0
_DURATION_SLACK_MIN = 10


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class GuardrailResult:
    """Outcome of running all guardrail checks against a recommendation."""

    passed: bool
    violations: list[str] = field(default_factory=list)
    safe_route_type: str = _DEFAULT_SAFE_ROUTE
    # Set when the LLM's metro lines were invalid and a valid route between the known stations exists.
    corrected_metro: dict | None = None
    # Claims in the reasoning that the collected tool data does not support.
    ungrounded_claims: list[str] = field(default_factory=list)
    # The route type the LLM named before normalisation/override (for the audit trail).
    original_route_type: str | None = None


def normalise_route_type(raw: object) -> str | None:
    """A valid route type from free text, or None. 'hybrid (Metro preferred, Drive...)' -> 'hybrid';
    'Bike + Metro' -> 'bike_metro'. Only the leading word counts, so 'metro or drive' -> 'metro'."""
    if not isinstance(raw, str):
        return None
    text = re.sub(r"bike\s*[+\-/ ]\s*metro", "bike_metro", raw.strip().lower())
    m = re.match(r"[a-z_]+", text)
    return m.group(0) if m and m.group(0) in VALID_ROUTE_TYPES else None


def _sentences(recommendation: dict) -> list[str]:
    out: list[str] = []
    for key in _CLAIM_FIELDS:
        v = recommendation.get(key)
        if isinstance(v, str):
            out += [x for x in re.split(r"(?<=[.!?;])\s+|\n+", v) if x.strip()]
    return out


def _metro_evidence(tool_results: dict) -> str | None:
    """What the collected tool data says about metro service: delays / normal / no_predictions /
    None when no tool gave a usable answer."""
    seen: list[str] = []
    for key in _METRO_TOOLS:
        v = tool_results.get(key)
        if isinstance(v, dict) and v.get("status") in {"delays", "normal", "no_predictions"}:
            seen.append(v["status"])
    for key in _DELAY_TOOLS:
        v = tool_results.get(key)
        if isinstance(v, dict) and "error" not in v and v.get("impact") != "unknown":
            seen.append("delays" if v.get("has_delays") else "normal")
    for status in ("delays", "normal", "no_predictions"):
        if status in seen:
            return status
    return None


def _wet_evidence(tool_results: dict) -> bool | None:
    """True if the weather tool shows rain/snow/storm, False if it shows dry, None if not collected."""
    weather = tool_results.get("get_weather")
    if not isinstance(weather, dict) or "error" in weather:
        return None
    if str(weather.get("condition", "")).lower() in _WET_CONDITIONS:
        return True
    try:
        return int(weather.get("precipitation_probability", 0)) >= _WET_PRECIP_PCT
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Guardrails class
# ---------------------------------------------------------------------------


class RecommendationGuardrails:
    """Validates and corrects LLM route recommendations.

    Usage:
        result = guardrails.validate(recommendation_dict, tool_results_dict)
        if not result.passed:
            logger.warning(result.violations)
        route_type = result.safe_route_type
    """

    def validate(
        self,
        recommendation: dict,
        tool_results: dict,
        origin_station: str | None = None,
        destination_station: str | None = None,
    ) -> GuardrailResult:
        """Run all sanity and safety checks.

        Args:
            recommendation: The LLM's inner recommendation dict
                (keys: route_type, reasoning, confidence, predicted_duration, …)
            tool_results: Tool results from the agentic loop
                (used to read live weather data)
            origin_station / destination_station: Resolved Metro stations for the trip, when the
                caller knows them. Otherwise the LLM's own board_station / alight_station are used.

        Returns:
            GuardrailResult with passed flag, list of violations,
            and a safe route_type to use (original if all clear, fallback otherwise)
        """
        route_type: str = recommendation.get("route_type", _DEFAULT_SAFE_ROUTE)
        original_route_type = route_type if isinstance(route_type, str) else None
        violations: list[str] = []

        # 0. Free-text route type -> its leading valid type (informational)
        if isinstance(route_type, str) and route_type not in VALID_ROUTE_TYPES:
            normalised = normalise_route_type(route_type)
            if normalised:
                violations.append(f"Route type normalised from {route_type!r} to {normalised!r}")
                route_type = normalised

        # 1. Route type sanity check
        type_violation = self._check_route_type(route_type)
        if type_violation:
            violations.append(type_violation)

        # 2. Duration sanity check (non-fatal — log only, don't change route)
        duration_violation = self._check_duration(recommendation)
        if duration_violation:
            violations.append(duration_violation)

        # 3. Weather safety check
        weather_violation = self._check_weather_safety(route_type, tool_results)
        if weather_violation:
            violations.append(weather_violation)

        # 4. Metro line sanity check (non-fatal: the route type is kept, a corrected route is offered)
        corrected_metro: dict | None = None
        line_violation, corrected_metro = self._check_metro_lines(
            recommendation, origin_station, destination_station
        )
        if line_violation:
            violations.append(line_violation)

        # 5. Grounding: do the claims in the reasoning match the data the agent collected?
        ungrounded, false_metro_outage = self._check_grounding(recommendation, tool_results)
        violations += [f"Ungrounded claim: {c}" for c in ungrounded]

        passed = len(violations) == 0
        safe_route_type = self._safe_fallback_route(route_type, violations)
        if (
            false_metro_outage
            and safe_route_type in VALID_ROUTE_TYPES
            and safe_route_type != _DEFAULT_SAFE_ROUTE
        ):
            violations.append(
                f"Ungrounded claim: '{safe_route_type}' was chosen because metro is down, but the "
                "tool data shows normal service — reverting to metro"
            )
            safe_route_type = _DEFAULT_SAFE_ROUTE

        return GuardrailResult(
            passed=passed,
            violations=violations,
            safe_route_type=safe_route_type,
            corrected_metro=corrected_metro,
            ungrounded_claims=ungrounded,
            original_route_type=original_route_type,
        )

    def reconcile_metro_plan(self, recommendation: dict, plan: dict) -> str | None:
        """Violation text if the stations/lines the LLM named differ from the computed route's.

        Nothing named means nothing to contradict. Informational: the computed route is what the
        user is shown, and the caller overwrites the LLM's claims with it.
        """
        named = {
            k: v
            for k in ("board_station", "transfer_station", "alight_station")
            if isinstance(v := recommendation.get(k), str) and v.strip()
        }
        if isinstance(recommendation.get("lines"), list) and recommendation["lines"]:
            named["lines"] = recommendation["lines"]
        if not named:
            return None
        net = get_network()

        def station(v: object) -> str | None:
            return net.resolve(v) if isinstance(v, str) else None

        lines = recommendation.get("lines")
        claimed_lines = [str(x).strip().upper() for x in lines] if isinstance(lines, list) else []
        same = (
            (
                not named.get("board_station")
                or station(named["board_station"]) == plan["board_station"]
            )
            and (
                not named.get("alight_station")
                or station(named["alight_station"]) == plan["alight_station"]
            )
            and (
                not named.get("transfer_station")
                or station(named["transfer_station"]) == plan["transfer_station"]
            )
            and (not claimed_lines or claimed_lines == list(plan["lines"]))
        )
        if same:
            return None
        return (
            f"Metro plan replaced: LLM said {named}, but the route computed from your locations is "
            f"{plan['lines']} from {plan['board_station']} to {plan['alight_station']}"
            + (f" via {plan['transfer_station']}" if plan["transfer_station"] else "")
        )

    def check_duration_against_route(
        self, recommendation: dict, computed_minutes: float | None
    ) -> str | None:
        """Violation text if the LLM's own time estimate is far from the computed route's time.

        Informational: the computed route is what the user is shown; this flags a model that is
        guessing. Tolerates a factor of 2 or 10 minutes, whichever is larger.
        """
        if not computed_minutes:
            return None
        for key in ("estimated_time_minutes", "predicted_duration_minutes"):
            try:
                est = float(recommendation.get(key))
            except (TypeError, ValueError):
                continue
            if abs(est - computed_minutes) <= _DURATION_SLACK_MIN:
                return None
            ratio = max(est, computed_minutes) / max(min(est, computed_minutes), 1)
            if ratio > _DURATION_RATIO:
                return (
                    f"Unrealistic duration: LLM estimated {est:.0f} min but the computed route "
                    f"takes {computed_minutes:.0f} min"
                )
            return None
        return None

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def _check_route_type(self, route_type: str) -> str | None:
        """Return a violation message if route_type is not a known valid value."""
        if not isinstance(route_type, str) or route_type not in VALID_ROUTE_TYPES:
            return (
                f"Invalid route_type '{route_type}' from LLM — "
                f"expected one of {sorted(VALID_ROUTE_TYPES)}"
            )
        return None

    def _check_duration(self, recommendation: dict) -> str | None:
        """Return a violation message if predicted duration is unrealistic.

        Duration violations are purely informational — the route_type is NOT
        changed because the type itself may still be correct.
        """
        # Prefer legacy key for backward compatibility; fall back to enhanced format.
        duration_key = "predicted_duration_minutes"
        duration = recommendation.get(duration_key)
        if duration is None:
            duration_key = "estimated_time_minutes"
            duration = recommendation.get(duration_key)
            if duration is None:
                return None

        try:
            duration = int(duration)
        except (TypeError, ValueError):
            return f"Non-numeric {duration_key}: {duration!r}"

        if duration > MAX_REALISTIC_DURATION:
            return (
                f"Unrealistic duration {duration} min (> {MAX_REALISTIC_DURATION} min) — "
                "LLM may have miscalculated; using recommended route type but verify"
            )
        if duration < MIN_REALISTIC_DURATION:
            return (
                f"Unrealistic duration {duration} min (< {MIN_REALISTIC_DURATION} min) — "
                "LLM may have miscalculated; using recommended route type but verify"
            )
        return None

    def _check_metro_lines(
        self,
        recommendation: dict,
        origin_station: str | None,
        destination_station: str | None,
    ) -> tuple[str | None, dict | None]:
        """Validate the metro lines the LLM named. Fails open when it named none.

        Returns (violation message or None, corrected route or None).
        """
        lines = recommendation.get("lines")
        if not isinstance(lines, list) or not lines:
            return None, None

        board = origin_station or recommendation.get("board_station")
        alight = destination_station or recommendation.get("alight_station")
        board = board if isinstance(board, str) else None
        alight = alight if isinstance(alight, str) else None
        transfer = recommendation.get("transfer_station")
        transfer = transfer if isinstance(transfer, str) else None

        network = get_network()
        ok, reason = network.validate_route(board, alight, [str(x) for x in lines], transfer)
        if ok:
            return None, None

        corrected = network.best_route(board, alight) if board and alight else None
        suffix = " — corrected route available" if corrected else ""
        return f"Invalid metro lines from LLM: {reason}{suffix}", corrected

    def _check_grounding(self, recommendation: dict, tool_results: dict) -> tuple[list[str], bool]:
        """Compare claims in the reasoning with the tool data.

        Returns (descriptions of unsupported claims, True if a metro outage was claimed and the
        tool data affirmatively shows normal service). A claim with no tool data behind it is
        reported as unverified; a claim the data contradicts is reported as contradicted.
        """
        claims: list[str] = []
        false_outage = False
        sentences = _sentences(recommendation)

        metro_down = [
            x
            for x in sentences
            if _METRO_WORDS.search(x) and _METRO_DOWN.search(x) and not _NEGATED.search(x)
        ]
        if metro_down:
            evidence = _metro_evidence(tool_results)
            if evidence == "normal":
                claims.append(
                    f"metro disruption contradicted by tool data (normal service): {metro_down[0][:120]!r}"
                )
                false_outage = True
            elif evidence == "no_predictions":
                claims.append(
                    f"metro disruption not supported (no incidents; train feed empty, which is "
                    f"normal off-hours): {metro_down[0][:120]!r}"
                )
            elif evidence is None:
                claims.append(
                    f"metro disruption claimed but no status tool was consulted: {metro_down[0][:120]!r}"
                )

        wet = [x for x in sentences if _WET_WEATHER.search(x) and not _NEGATED.search(x)]
        if wet:
            evidence_wet = _wet_evidence(tool_results)
            if evidence_wet is False:
                claims.append(f"wet weather contradicted by tool data (dry): {wet[0][:120]!r}")
            elif evidence_wet is None:
                claims.append(f"wet weather claimed but weather was not checked: {wet[0][:120]!r}")

        return claims, false_outage

    def _check_weather_safety(
        self,
        route_type: str,
        tool_results: dict,
    ) -> str | None:
        """Return a violation message if the route is unsafe given current weather.

        Fails open: if weather data is missing, no violation is raised.
        """
        weather = tool_results.get("get_weather", {})
        if not weather or not isinstance(weather, dict):
            return None

        condition: str = str(weather.get("condition", "")).lower()
        try:
            precip_raw = weather.get("precipitation_probability", 0)
            precip: int = int(precip_raw)
        except (TypeError, ValueError):
            precip = 0

        # Determine effective weather key for lookup
        effective_condition: str | None = None
        if condition in _WEATHER_UNSAFE_MODES:
            effective_condition = condition
        elif precip > _HEAVY_RAIN_THRESHOLD:
            # High precip probability → treat as rain even if condition string differs
            effective_condition = "rain"

        if effective_condition is None:
            return None

        unsafe_modes = _WEATHER_UNSAFE_MODES[effective_condition]
        if route_type in unsafe_modes:
            return (
                f"Unsafe route '{route_type}' in {effective_condition} conditions "
                f"(precip={precip}%) — switching to safe fallback"
            )
        return None

    # ------------------------------------------------------------------
    # Fallback resolution
    # ------------------------------------------------------------------

    def _safe_fallback_route(
        self,
        route_type: str,
        violations: list[str],
    ) -> str:
        """Determine which route type to actually use.

        Rules (in order):
        1. No violations → keep the LLM's choice
        2. Only informational violation(s) (duration, metro lines, normalised type, ungrounded claims) → keep the LLM's choice (type is still valid)
        3. Invalid type or weather safety violation → return _DEFAULT_SAFE_ROUTE
        """
        if not violations:
            return route_type

        # If every violation is a duration-only violation, the route type is still ok
        informational = (
            "Unrealistic duration",
            "Non-numeric",
            "Invalid metro lines",
            "Route type normalised",
            "Metro plan replaced",
            "Ungrounded claim",
        )
        type_or_weather_violations = [
            v for v in violations if not any(i in v for i in informational)
        ]
        if not type_or_weather_violations:
            return route_type

        return _DEFAULT_SAFE_ROUTE


# Module-level singleton — import and use directly
guardrails = RecommendationGuardrails()
