"""Training-aware inputs for the route decision: your real riding pace and today's training context.

Source of data: your own Strava bulk export (Settings > My Account > Download or Delete Your
Account > Get Started > Request Your Archive), specifically `activities.csv`. That file is yours;
nothing here calls the Strava API, so the API agreement's limits on AI use of API data do not apply,
and nothing is sent to an LLM or an outside service. Everything below is plain descriptive
statistics (medians, sums) and fixed rules, not a trained model.

Two outputs feed src/routing/scoring.py:
  * bike_speed_mph: median moving speed of your recent rides, to replace the mapping API's generic
    cycling pace when timing a ride.
  * bike_bonus_minutes: how much better or worse riding is today, from the planned session
    (data/training_plan.yaml) and recent load (acute vs chronic training time).

Training plan file (optional), e.g. data/training_plan.yaml:

    weekly:            # default for each weekday
      monday: easy
      tuesday: hard
      saturday: key
    dates:             # overrides for specific days
      2026-11-21: rest
Each value is one of: rest, easy, moderate, hard, key.
"""

from __future__ import annotations

import csv
import logging
import statistics
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

SESSION_KINDS = ("rest", "easy", "moderate", "hard", "key")

# Minutes of benefit (+) or cost (-) of adding a commute ride on a day with this planned session.
SESSION_BONUS = {"rest": -10.0, "easy": 15.0, "moderate": 0.0, "hard": -15.0, "key": -25.0}
DAY_BEFORE_KEY_PENALTY = -10.0
SPIKE_ACWR, LOW_ACWR = 1.5, 0.8  # acute:chronic load ratios
SPIKE_PENALTY, LOW_BONUS = -15.0, 5.0
MAX_BONUS = 30.0

MIN_RIDES_FOR_PACE = 5
PACE_WINDOW_DAYS = 120
MIN_PACE_MPH, MAX_PACE_MPH = 6.0, 25.0  # anything outside is a data error or not a commute pace
MIN_HISTORY_DAYS_FOR_LOAD = 10

_MS_TO_MPH = 2.23694
_DATE_FORMATS = ("%b %d, %Y, %I:%M:%S %p", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d")


@dataclass(frozen=True)
class Activity:
    when: datetime
    kind: str  # Strava's activity type: Ride, Run, ...
    moving_s: float
    speed_ms: float | None = None  # average moving speed
    commute: bool = False


@dataclass
class TrainingContext:
    bike_bonus_minutes: float = 0.0
    bike_speed_mph: float | None = None
    reasons: list[str] = field(default_factory=list)
    rides_used: int = 0
    acwr: float | None = None
    planned: str | None = None

    def as_dict(self) -> dict:
        return {
            "bike_bonus_minutes": self.bike_bonus_minutes,
            "bike_speed_mph": self.bike_speed_mph,
            "reasons": self.reasons,
            "rides_used": self.rides_used,
            "acwr": None if self.acwr is None else round(self.acwr, 2),
            "planned": self.planned,
        }


# --------------------------------------------------------------------------------------------
# Reading the export
# --------------------------------------------------------------------------------------------


def _parse_when(text: str) -> datetime | None:
    text = (text or "").strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _num(text: str | None) -> float | None:
    try:
        v = float(str(text).replace(",", "").strip())
    except (TypeError, ValueError):
        return None
    return v if v == v else None  # NaN


def load_activities(path: Path | str) -> list[Activity]:
    """Activities from a Strava export's activities.csv; [] if the file is missing or unreadable.

    The export repeats some headers (two 'Elapsed Time' and two 'Distance' columns, the second of
    each in base units), so columns are located by name and the LAST match wins. Rows that cannot
    be parsed are skipped.
    """
    p = Path(path)
    if not p.exists():
        return []
    try:
        with p.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
    except (OSError, UnicodeDecodeError, csv.Error) as e:
        logger.warning("Could not read %s: %s", p, e)
        return []
    if not rows:
        return []

    header = [h.strip().lower() for h in rows[0]]

    def col(name: str) -> int | None:
        hits = [i for i, h in enumerate(header) if h == name]
        return hits[-1] if hits else None

    c_date, c_type = col("activity date"), col("activity type")
    c_move, c_speed, c_commute = col("moving time"), col("average speed"), col("commute")
    if c_date is None or c_type is None or c_move is None:
        logger.warning("%s does not look like a Strava activities.csv (missing columns)", p)
        return []

    def cell(row: list[str], i: int | None) -> str | None:
        return row[i] if i is not None and i < len(row) else None

    out: list[Activity] = []
    for row in rows[1:]:
        when = _parse_when(cell(row, c_date) or "")
        moving = _num(cell(row, c_move))
        if when is None or moving is None or moving <= 0:
            continue
        out.append(
            Activity(
                when=when,
                kind=(cell(row, c_type) or "").strip(),
                moving_s=moving,
                speed_ms=_num(cell(row, c_speed)),
                commute=(cell(row, c_commute) or "").strip().lower() in ("true", "1", "yes"),
            )
        )
    return sorted(out, key=lambda a: a.when)


# --------------------------------------------------------------------------------------------
# Pace and load
# --------------------------------------------------------------------------------------------


def ride_pace(
    activities: list[Activity], today: date, *, allow_older: bool = False
) -> tuple[float | None, int]:
    """(median riding speed in mph, rides used) from outdoor rides.

    Uses the last PACE_WINDOW_DAYS; your commute-flagged rides if there are enough of them, else
    all outdoor rides. With `allow_older`, too few recent rides falls back to your whole history.
    None if there is too little data or the result is implausible.
    """

    def pick(since: date | None) -> list[Activity]:
        rides = [
            a
            for a in activities
            if a.kind == "Ride"
            and a.speed_ms
            and a.when.date() <= today
            and (since is None or a.when.date() >= since)
        ]
        commutes = [a for a in rides if a.commute]
        return commutes if len(commutes) >= MIN_RIDES_FOR_PACE else rides

    chosen = pick(today - timedelta(days=PACE_WINDOW_DAYS))
    if len(chosen) < MIN_RIDES_FOR_PACE and allow_older:
        chosen = pick(None)
    if len(chosen) < MIN_RIDES_FOR_PACE:
        return None, len(chosen)
    mph = statistics.median(a.speed_ms * _MS_TO_MPH for a in chosen)
    if not MIN_PACE_MPH <= mph <= MAX_PACE_MPH:
        return None, len(chosen)
    return round(mph, 1), len(chosen)


def load_ratio(activities: list[Activity], today: date) -> float | None:
    """Acute (last 7 days) over chronic (last 28 days, per week) training time, or None.

    Moving minutes across all activity types. Needs at least MIN_HISTORY_DAYS_FOR_LOAD days of
    history and a non-zero chronic load.
    """
    if (
        not activities
        or (today - min(a.when for a in activities).date()).days < MIN_HISTORY_DAYS_FOR_LOAD
    ):
        return None
    end = today  # activities dated today count as part of the load
    acute = sum(a.moving_s for a in activities if 0 <= (end - a.when.date()).days < 7)
    chronic = sum(a.moving_s for a in activities if 0 <= (end - a.when.date()).days < 28) / 4
    return acute / chronic if chronic > 0 else None


# --------------------------------------------------------------------------------------------
# Plan and policy
# --------------------------------------------------------------------------------------------

_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def load_plan(path: Path | str) -> dict:
    """The training plan as {"weekly": {weekday: kind}, "dates": {date: kind}}; {} if absent/invalid."""
    p = Path(path)
    if not p.exists():
        return {}
    try:
        raw = yaml.safe_load(p.read_text()) or {}
    except (
        OSError,
        ValueError,
        yaml.YAMLError,
    ) as e:  # ValueError: impossible dates like 2026-13-45
        logger.warning("Could not read training plan %s: %s", p, e)
        return {}
    if not isinstance(raw, dict):
        return {}
    weekly = {
        str(k).lower(): str(v).lower()
        for k, v in (raw.get("weekly") or {}).items()
        if str(k).lower() in _WEEKDAYS and str(v).lower() in SESSION_KINDS
    }
    dates = {}
    for k, v in (raw.get("dates") or {}).items():
        d = k if isinstance(k, date) else _parse_when(str(k))
        if d is not None and str(v).lower() in SESSION_KINDS:
            dates[d.date() if isinstance(d, datetime) else d] = str(v).lower()
    return {"weekly": weekly, "dates": dates}


def planned_session(plan: dict, day: date) -> str | None:
    """Planned session on `day`: a date override beats the weekly default."""
    if not plan:
        return None
    return plan.get("dates", {}).get(day) or plan.get("weekly", {}).get(_WEEKDAYS[day.weekday()])


def bike_bonus(
    planned_today: str | None, planned_tomorrow: str | None, acwr: float | None
) -> tuple[float, list[str]]:
    """Fixed-rule benefit (+) or cost (-), in minutes, of riding the commute today, with reasons."""
    bonus, why = 0.0, []
    if SESSION_BONUS.get(planned_today):
        bonus += SESSION_BONUS[planned_today]
        verb = "favours" if SESSION_BONUS[planned_today] > 0 else "argues against"
        why.append(f"a {planned_today} session is planned today, which {verb} an extra ride")
    if planned_tomorrow == "key" and planned_today != "rest":
        bonus += DAY_BEFORE_KEY_PENALTY
        why.append("a key session is planned tomorrow, so save your legs")
    if acwr is not None:
        if acwr > SPIKE_ACWR:
            bonus += SPIKE_PENALTY
            why.append(f"recent load is {acwr:.1f}x your usual, a spike")
        elif acwr < LOW_ACWR:
            bonus += LOW_BONUS
            why.append(f"recent load is {acwr:.1f}x your usual, so there is room to ride")
    return max(-MAX_BONUS, min(MAX_BONUS, bonus)), why


def training_context(
    today: date,
    activities: list[Activity] | None = None,
    plan: dict | None = None,
) -> TrainingContext:
    """Everything the decision model takes from your training data for `today`."""
    activities = activities or []
    plan = plan or {}
    pace, rides = ride_pace(activities, today)
    older = False
    if pace is None:
        pace, rides = ride_pace(activities, today, allow_older=True)
        older = pace is not None
    acwr = load_ratio(activities, today)
    planned = planned_session(plan, today)
    bonus, why = bike_bonus(planned, planned_session(plan, today + timedelta(days=1)), acwr)
    if pace:
        basis = "all-time (no recent rides)" if older else "recent"
        why = [*why, f"your {basis} riding pace is {pace} mph ({rides} rides)"]
    return TrainingContext(
        bike_bonus_minutes=bonus,
        bike_speed_mph=pace,
        reasons=why,
        rides_used=rides,
        acwr=acwr,
        planned=planned,
    )


# --------------------------------------------------------------------------------------------
# Cached loading from configured paths
# --------------------------------------------------------------------------------------------

_cache: dict[str, tuple[float, object]] = {}


def _cached(path: Path | str, loader):
    p = Path(path)
    try:
        mtime = p.stat().st_mtime
    except OSError:
        return loader(p)  # missing: loader returns its empty value
    hit = _cache.get(str(p))
    if hit and hit[0] == mtime:
        return hit[1]
    value = loader(p)
    _cache[str(p)] = (mtime, value)
    return value


def current_context(
    today: date, activities_path: Path | str, plan_path: Path | str
) -> TrainingContext:
    """training_context() from the configured files; an empty context if neither exists."""
    return training_context(
        today,
        _cached(activities_path, load_activities),
        _cached(plan_path, load_plan),
    )
