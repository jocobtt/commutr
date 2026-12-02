"""Deterministic route choice: a linear cost over interpretable features, then a softmax.

Why this exists: evals showed the LLM picks metro regardless of conditions and gets lines wrong.
Choosing between a handful of computed routes is a discrete-choice problem, so this module scores
them the way a multinomial/conditional logit does:

    cost(route) = sum_k beta_k * feature_k(route, conditions)        (units: equivalent minutes)
    P(route)    = softmax(-cost / temperature)

Every beta reads as a tradeoff ("a transfer costs 4 minutes", "an hour of my time is worth $25"),
so the explanation of a choice is just its largest cost differences. The betas default to priors
that are sensible for a commuter; routing/choice_model.py can refit them from logged choices,
shrinking toward these priors so a small log cannot produce wild weights.

Pure functions, no I/O. Safety (storm, snow, heavy rain) is a HARD constraint taken from the same
table the guardrails use, never a trade-off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from src.services.guardrails import _HEAVY_RAIN_THRESHOLD, _WEATHER_UNSAFE_MODES

MODES = ("metro", "drive", "bike", "bike_metro")

# Features, in a fixed order. cost = sum(beta[f] * x[f]); every beta > 0 except bike_bonus (< 0:
# a benefit), and the optimiser only ever rescales betas, so signs are preserved.
FEATURES = (
    "minutes",  # door-to-door expected time
    "dollars",  # out-of-pocket cost
    "transfers",  # line changes
    "late_prob",  # probability of arriving late (after slack)
    "rain_exposure",  # outdoor minutes x rain intensity
    "cold_exposure",  # outdoor minutes x degrees below 40F / 10
    "wind_exposure",  # biking minutes x mph over 15 / 10
    "pref_rank",  # position in the preferred-modes list (0 = most preferred)
    "bike_effort",  # minutes spent pedalling
    "bike_bonus",  # training hook: minutes of benefit for riding today (see Context)
)

DEFAULT_BETAS: dict[str, float] = {
    "minutes": 1.0,
    "dollars": 2.4,  # = a $25/hour value of time
    "transfers": 4.0,  # minutes of hassle per line change
    "late_prob": 40.0,  # minutes of pain if late, times P(late)
    "rain_exposure": 0.5,  # per outdoor minute at full rain intensity
    "cold_exposure": 0.3,
    "wind_exposure": 0.3,
    "pref_rank": 1.5,
    "bike_effort": 0.15,
    "bike_bonus": -1.0,
}

# Softmax temperature in minutes: a 5 minute cost advantage is a ~73% vs 27% split between two options.
DEFAULT_TEMPERATURE = 5.0

_WET = frozenset({"rain", "snow", "storm"})

# Hard limits for riding, beyond the weather table in the guardrails: below this it is icy, above
# this wind is a hazard. Never traded against time or cost.
MIN_BIKE_TEMP_F = 20.0
MAX_BIKE_WIND_MPH = 30.0


@dataclass(frozen=True)
class Candidate:
    """One way of making the trip, as computed by the route builders."""

    mode: str  # one of MODES
    minutes: float  # expected door-to-door time
    cost_usd: float = 0.0
    transfers: int = 0
    outdoor_minutes: float = 0.0  # time walking or biking, exposed to the weather
    bike_minutes: float = 0.0  # subset of outdoor_minutes spent on a bike
    free_flow_minutes: float | None = None  # drive: time without traffic, to measure congestion
    incidents_on_route: int = 0  # metro: alerts touching this trip's stations


@dataclass(frozen=True)
class Context:
    """Conditions the choice is made under."""

    condition: str = "clear"  # clear | clouds | rain | snow | storm ...
    precip_probability: float = 0.0  # percent
    temperature_f: float = 65.0
    wind_mph: float = 5.0
    slack_minutes: float | None = (
        None  # spare time before the latest acceptable arrival; None = unknown
    )
    max_minutes: float = 90.0  # anything slower is infeasible
    preferred_modes: tuple[str, ...] = ("metro", "bike")
    bike_bonus_minutes: float = (
        0.0  # >0 favours riding today (e.g. an easy day in a training block)
    )
    betas: dict[str, float] | None = None  # override DEFAULT_BETAS (e.g. fitted weights)
    temperature: float = DEFAULT_TEMPERATURE

    def __post_init__(self) -> None:
        # Weather feeds capitalise inconsistently ("Storm"); safety rules must not depend on it.
        object.__setattr__(self, "condition", str(self.condition or "").strip().lower())


@dataclass
class Scored:
    mode: str
    cost: float
    probability: float
    feasible: bool
    reason: str  # why infeasible, else ""
    features: dict[str, float]
    terms: dict[str, float]  # beta * feature, in minutes; sums to cost
    minutes: float
    cost_usd: float


@dataclass
class Decision:
    ranked: list[Scored]  # feasible first, lowest cost first
    chosen: Scored
    confidence: float  # P(chosen)
    margin_minutes: float  # cost gap to the runner-up (0 if none)
    explanation: str
    all_infeasible: bool = False
    betas: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        def row(s: Scored) -> dict:
            return {
                "mode": s.mode,
                "cost": round(s.cost, 2),
                "probability": round(s.probability, 3),
                "feasible": s.feasible,
                "reason": s.reason,
                "minutes": round(s.minutes, 1),
                "cost_usd": round(s.cost_usd, 2),
                "terms": {k: round(v, 2) for k, v in s.terms.items() if abs(v) >= 0.005},
                "features": {k: round(v, 3) for k, v in s.features.items()},
            }

        return {
            "chosen": self.chosen.mode,
            "confidence": round(self.confidence, 3),
            "margin_minutes": round(self.margin_minutes, 2),
            "explanation": self.explanation,
            "all_infeasible": self.all_infeasible,
            "ranked": [row(s) for s in self.ranked],
        }


# --------------------------------------------------------------------------------------------
# Late probability: a prior model, refinable from outcomes later
# --------------------------------------------------------------------------------------------

BASE_LATE = {"metro": 0.06, "drive": 0.10, "bike": 0.05, "bike_metro": 0.08}
INCIDENT_LATE = 0.40  # P(late) added when an alert touches the trip's stations
SLACK_SCALE = 20.0  # minutes of slack that cut lateness risk by a factor of e


def late_probability(c: Candidate, ctx: Context) -> float:
    """P(arriving later than the slack allows), from a simple prior per mode.

    Metro: base risk, plus a large bump if a live alert touches this trip. Drive: grows with
    congestion (expected time over free-flow time). Bike: base risk, higher in heavy rain.
    More slack shrinks every risk exponentially.
    """
    p = BASE_LATE.get(c.mode, 0.08)
    if c.mode in ("metro", "bike_metro") and c.incidents_on_route > 0:
        p = 1 - (1 - p) * (1 - INCIDENT_LATE)
    if c.mode == "drive" and c.free_flow_minutes and c.free_flow_minutes > 0:
        congestion = max(0.0, c.minutes / c.free_flow_minutes - 1.0)
        p = min(0.6, p + 0.5 * congestion)
    if c.mode in ("bike", "bike_metro") and (ctx.precip_probability >= 50 or ctx.condition in _WET):
        p = min(0.6, p + 0.10)
    if ctx.slack_minutes is not None:
        p *= math.exp(-max(ctx.slack_minutes, 0.0) / SLACK_SCALE)
    return min(max(p, 0.0), 1.0)


# --------------------------------------------------------------------------------------------
# Features and cost
# --------------------------------------------------------------------------------------------


def _rain_intensity(ctx: Context) -> float:
    p = max(0.0, min(ctx.precip_probability, 100.0)) / 100.0
    return 1.0 if ctx.condition in _WET else p


def features(c: Candidate, ctx: Context) -> dict[str, float]:
    """The raw (unweighted) feature vector for one candidate."""
    prefs = list(ctx.preferred_modes)
    # bike_metro counts as the more preferred of metro/bike; unknown modes rank last
    keys = ("metro", "bike") if c.mode == "bike_metro" else (c.mode,)
    ranks = [prefs.index(k) for k in keys if k in prefs]
    rank = min(ranks) if ranks else len(prefs)
    rides = c.bike_minutes > 0
    return {
        "minutes": c.minutes,
        "dollars": c.cost_usd,
        "transfers": float(c.transfers),
        "late_prob": late_probability(c, ctx),
        "rain_exposure": c.outdoor_minutes * _rain_intensity(ctx),
        "cold_exposure": c.outdoor_minutes * max(0.0, (40.0 - ctx.temperature_f) / 10.0),
        "wind_exposure": c.bike_minutes * max(0.0, (ctx.wind_mph - 15.0) / 10.0),
        "pref_rank": float(rank),
        "bike_effort": c.bike_minutes,
        "bike_bonus": ctx.bike_bonus_minutes if rides else 0.0,
    }


def cost_terms(x: dict[str, float], betas: dict[str, float]) -> dict[str, float]:
    return {f: betas.get(f, 0.0) * x.get(f, 0.0) for f in FEATURES}


def infeasible_reason(c: Candidate, ctx: Context) -> str:
    """Why this candidate must not be recommended, or ''. Safety is never traded off."""
    unsafe = _WEATHER_UNSAFE_MODES
    cond = ctx.condition if ctx.condition in unsafe else None
    if cond is None and ctx.precip_probability > _HEAVY_RAIN_THRESHOLD:
        cond = "rain"
    if cond and c.mode in unsafe[cond]:
        return f"unsafe in {cond} conditions"
    if c.bike_minutes > 0:
        if ctx.temperature_f < MIN_BIKE_TEMP_F:
            return f"too cold to ride safely ({ctx.temperature_f:.0f}F)"
        if ctx.wind_mph > MAX_BIKE_WIND_MPH:
            return f"too windy to ride safely ({ctx.wind_mph:.0f} mph)"
    if c.minutes > ctx.max_minutes:
        return f"takes {c.minutes:.0f} min, over the {ctx.max_minutes:.0f} min limit"
    return ""


# --------------------------------------------------------------------------------------------
# Choice
# --------------------------------------------------------------------------------------------

_LABELS = {
    "minutes": "travel time",
    "dollars": "cost",
    "transfers": "line changes",
    "late_prob": "risk of being late",
    "rain_exposure": "exposure to rain",
    "cold_exposure": "exposure to cold",
    "wind_exposure": "wind on the bike",
    "pref_rank": "your mode preference",
    "bike_effort": "effort of riding",
    "bike_bonus": "training benefit of riding",
}


def _softmax(costs: list[float], temperature: float) -> list[float]:
    t = max(temperature, 1e-6)
    lo = min(costs)
    w = [math.exp(-(c - lo) / t) for c in costs]
    s = sum(w)
    return [x / s for x in w]


def choose(candidates: list[Candidate], ctx: Context | None = None) -> Decision:
    """Score the candidates and pick one. Raises ValueError with no candidates.

    Infeasible candidates (unsafe, too slow) are ranked after the feasible ones and get probability
    0. If every candidate is infeasible the cheapest is still returned, flagged all_infeasible, so
    the caller can warn instead of failing.
    """
    ctx = ctx or Context()
    if not candidates:
        raise ValueError("no candidates to choose from")
    betas = {**DEFAULT_BETAS, **(ctx.betas or {})}

    rows: list[Scored] = []
    for c in candidates:
        x = features(c, ctx)
        terms = cost_terms(x, betas)
        reason = infeasible_reason(c, ctx)
        rows.append(
            Scored(
                mode=c.mode,
                cost=sum(terms.values()),
                probability=0.0,
                feasible=not reason,
                reason=reason,
                features=x,
                terms=terms,
                minutes=c.minutes,
                cost_usd=c.cost_usd,
            )
        )

    feasible = [r for r in rows if r.feasible]
    pool = feasible or rows
    for r, p in zip(pool, _softmax([r.cost for r in pool], ctx.temperature), strict=True):
        r.probability = p
    ranked = sorted(pool, key=lambda r: r.cost) + sorted(
        (r for r in rows if r not in pool), key=lambda r: r.cost
    )
    chosen = ranked[0]
    runner = ranked[1] if len(ranked) > 1 and ranked[1].feasible else None
    margin = (runner.cost - chosen.cost) if runner else 0.0
    return Decision(
        ranked=ranked,
        chosen=chosen,
        confidence=chosen.probability,
        margin_minutes=margin,
        explanation=explain(chosen, runner, [r for r in rows if not r.feasible], not feasible),
        all_infeasible=not feasible,
        betas=betas,
    )


def explain(
    chosen: Scored, runner: Scored | None, excluded: list[Scored], all_infeasible: bool
) -> str:
    """A plain-language reason built only from the numbers that decided it."""
    parts = [
        f"{chosen.mode.replace('_', ' + ')}: about {chosen.minutes:.0f} min door to door"
        + (f", ${chosen.cost_usd:.2f}" if chosen.cost_usd else "")
        + "."
    ]
    if all_infeasible:
        parts.append("No option met the safety and time limits; this is the least bad one.")
    if runner:
        diffs = sorted(
            ((chosen.terms[f] - runner.terms[f], f) for f in FEATURES),
            key=lambda d: abs(d[0]),
            reverse=True,
        )
        helped = [f for d, f in diffs if d < -0.5][:2]
        hurt = [f for d, f in diffs if d > 0.5][:1]
        other = runner.mode.replace("_", " + ")
        if helped:
            parts.append(f"Beats {other} on " + " and ".join(_LABELS[f] for f in helped) + ".")
        if hurt:
            parts.append(f"It is worse than {other} on {_LABELS[hurt[0]]}, which matters less.")
        if chosen.cost - runner.cost > -2.0:
            parts.append(
                f"Close call ({abs(chosen.cost - runner.cost):.1f} min-equivalents apart)."
            )
    for e in excluded:
        parts.append(f"{e.mode.replace('_', ' + ')} excluded: {e.reason}.")
    return " ".join(parts)
