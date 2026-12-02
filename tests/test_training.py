"""Training context: reading a Strava export, riding pace, load, the plan, and the policy."""

from datetime import date, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest

import src.services.mapping as mapping
import src.services.trip_incidents as ti
from src.config import settings
from src.routing.optimizer import RouteOptimizer
from src.services.training import (
    Activity,
    bike_bonus,
    current_context,
    load_activities,
    load_plan,
    load_ratio,
    planned_session,
    ride_pace,
    training_context,
)

TODAY = date(2026, 11, 16)  # a Monday

# Mirrors the real export's layout: duplicate "Elapsed Time"/"Distance" columns, base units second.
HEADER = (
    "Activity ID,Activity Date,Activity Name,Activity Type,Activity Description,Elapsed Time,"
    "Distance,Max Heart Rate,Relative Effort,Commute,Activity Private Note,Activity Gear,Filename,"
    "Athlete Weight,Bike Weight,Elapsed Time,Moving Time,Distance,Max Speed,Average Speed,"
    "Elevation Gain"
)


def row(i, when, kind="Ride", moving=3600, speed=6.7, commute="false", dist_m=24000):
    return (
        f'{i},"{when}",Ride {i},{kind},,{moving + 60},24.1,,,{commute},,,,,,'
        f"{moving + 60},{moving},{dist_m},12.0,{speed},100"
    )


def write_csv(path, rows):
    path.write_text("\n".join([HEADER, *rows]) + "\n")
    return path


def acts(n, days_ago_start=1, speed=6.7, kind="Ride", commute=False, minutes=60):
    return [
        Activity(
            datetime.combine(TODAY - timedelta(days=days_ago_start + i * 2), datetime.min.time()),
            kind,
            minutes * 60,
            speed,
            commute,
        )
        for i in range(n)
    ]


# ---- reading the export --------------------------------------------------------------------


def test_reads_export_with_duplicate_headers(tmp_path):
    p = write_csv(
        tmp_path / "a.csv",
        [
            row(1, "Nov 10, 2026, 7:30:12 AM", speed=6.7, commute="true"),
            row(2, "Nov 12, 2026, 5:45:00 PM", kind="Run", moving=1800, speed=3.1),
        ],
    )
    a = load_activities(p)
    assert [x.kind for x in a] == ["Ride", "Run"]
    assert a[0].moving_s == 3600 and a[0].speed_ms == 6.7 and a[0].commute is True
    assert a[0].when == datetime(2026, 11, 10, 7, 30, 12)


def test_bad_rows_are_skipped_not_fatal(tmp_path):
    p = write_csv(
        tmp_path / "a.csv",
        [
            "garbage",
            row(1, "not a date"),
            row(2, "Nov 10, 2026, 7:30:12 AM", moving=0),
            row(3, "Nov 10, 2026, 7:30:12 AM"),
        ],
    )
    assert len(load_activities(p)) == 1


def test_missing_wrong_or_empty_files_give_nothing(tmp_path):
    assert load_activities(tmp_path / "nope.csv") == []
    (tmp_path / "x.csv").write_text("a,b,c\n1,2,3\n")
    assert load_activities(tmp_path / "x.csv") == []
    (tmp_path / "e.csv").write_text("")
    assert load_activities(tmp_path / "e.csv") == []


# ---- pace ------------------------------------------------------------------------------------


def test_pace_is_the_median_of_recent_rides_in_mph():
    mph, n = ride_pace(acts(7, speed=6.7), TODAY)
    assert (mph, n) == (15.0, 7)  # 6.7 m/s = 15.0 mph


def test_commute_rides_win_when_there_are_enough():
    mixed = [*acts(6, speed=8.9), *acts(6, speed=5.4, commute=True)]
    assert ride_pace(mixed, TODAY)[0] == 12.1  # the 5.4 m/s commute rides, not the fast group rides
    few = [*acts(6, speed=8.9), *acts(2, speed=5.4, commute=True)]
    assert ride_pace(few, TODAY)[0] > 15  # too few commutes: all rides


def test_old_rides_are_used_only_when_allowed_and_labelled():
    old = acts(8, days_ago_start=300, speed=6.7)
    assert ride_pace(old, TODAY)[0] is None
    assert ride_pace(old, TODAY, allow_older=True) == (15.0, 8)
    ctx = training_context(TODAY, old)
    assert ctx.bike_speed_mph == 15.0 and any("all-time" in r for r in ctx.reasons)
    assert not any("all-time" in r for r in training_context(TODAY, acts(8)).reasons)


def test_only_outdoor_rides_count():
    assert ride_pace(acts(10, kind="Virtual Ride") + acts(10, kind="Run"), TODAY)[0] is None


def test_too_little_or_old_or_implausible_data_gives_no_pace():
    assert ride_pace(acts(4), TODAY)[0] is None
    old = acts(8, days_ago_start=200)
    assert ride_pace(old, TODAY)[0] is None
    assert ride_pace(acts(8, speed=1.0), TODAY)[0] is None  # 2.2 mph: a data error
    assert ride_pace(acts(8, speed=15.0), TODAY)[0] is None  # 33 mph


# ---- load ------------------------------------------------------------------------------------


def steady(weeks=4, per_week=3, minutes=60):
    return [
        Activity(
            datetime.combine(TODAY - timedelta(days=d), datetime.min.time()),
            "Ride",
            minutes * 60,
            6.7,
        )
        for w in range(weeks)
        for d in [w * 7 + k * 2 + 1 for k in range(per_week)]
    ]


def test_steady_training_has_a_ratio_near_one():
    assert load_ratio(steady(), TODAY) == pytest.approx(1.0, abs=0.2)


def test_a_sudden_big_week_is_a_spike():
    spike = [*steady(weeks=4, per_week=2), *acts(6, days_ago_start=0, minutes=120)]
    assert load_ratio(spike, TODAY) > 1.5


def test_a_quiet_week_is_low():
    quiet = [a for a in steady(weeks=4, per_week=4) if (TODAY - a.when.date()).days >= 8]
    assert load_ratio(quiet, TODAY) < 0.8


def test_not_enough_history_means_no_ratio():
    assert load_ratio(acts(2, days_ago_start=1), TODAY) is None
    assert load_ratio([], TODAY) is None


# ---- plan ------------------------------------------------------------------------------------


def test_plan_date_overrides_weekly(tmp_path):
    p = tmp_path / "plan.yaml"
    p.write_text(
        "weekly:\n  monday: easy\n  tuesday: HARD\n  funday: easy\n  friday: nonsense\ndates:\n  2026-11-16: key\n"
    )
    plan = load_plan(p)
    assert planned_session(plan, TODAY) == "key"  # date override
    assert planned_session(plan, TODAY + timedelta(days=1)) == "hard"  # weekly, case-insensitive
    assert planned_session(plan, TODAY + timedelta(days=4)) is None  # invalid value ignored
    assert "funday" not in plan["weekly"]


def test_impossible_date_in_plan_is_survivable(tmp_path):
    p = tmp_path / "plan.yaml"
    p.write_text("weekly:\n  monday: easy\ndates:\n  2026-13-45: easy\n")
    assert load_plan(p) == {}  # unreadable plan: ignored with a warning, never a crash


def test_missing_or_broken_plan_is_empty(tmp_path):
    assert load_plan(tmp_path / "none.yaml") == {}
    (tmp_path / "bad.yaml").write_text("weekly: [unclosed")
    assert load_plan(tmp_path / "bad.yaml") == {}
    (tmp_path / "list.yaml").write_text("- a\n- b\n")
    assert load_plan(tmp_path / "list.yaml") == {}
    assert planned_session({}, TODAY) is None


# ---- policy ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "today,tomorrow,acwr,expected",
    [
        (None, None, None, 0.0),
        ("easy", None, None, 15.0),
        ("moderate", None, None, 0.0),
        ("hard", None, None, -15.0),
        ("key", None, None, -25.0),
        ("rest", None, None, -10.0),
        ("easy", "key", None, 5.0),  # an easy day before a key session: still ride, but less
        ("rest", "key", None, -10.0),  # already resting; no extra penalty
        (None, None, 1.8, -15.0),
        (None, None, 0.5, 5.0),
        (None, None, 1.0, 0.0),
        ("key", "key", 1.8, -30.0),  # clamped at -30
        ("easy", None, 0.5, 20.0),
    ],
)
def test_bike_bonus_policy(today, tomorrow, acwr, expected):
    bonus, why = bike_bonus(today, tomorrow, acwr)
    assert bonus == expected
    assert bool(why) == (expected != 0)  # every adjustment comes with a reason


def test_policy_gives_a_reason_for_every_adjustment():
    assert bike_bonus("easy", None, None)[1]
    assert bike_bonus(None, "key", 1.8)[1]
    assert bike_bonus(None, None, None)[1] == []


def test_training_context_combines_everything():
    plan = {"weekly": {"monday": "easy"}, "dates": {}}
    ctx = training_context(TODAY, steady(), plan)
    assert ctx.planned == "easy" and ctx.bike_bonus_minutes == 15.0
    assert ctx.bike_speed_mph == 15.0 and any("pace" in r for r in ctx.reasons)
    assert training_context(TODAY).bike_bonus_minutes == 0.0


def test_current_context_reads_files_and_survives_their_absence(tmp_path):
    assert current_context(TODAY, tmp_path / "a.csv", tmp_path / "p.yaml").bike_bonus_minutes == 0.0
    (tmp_path / "p.yaml").write_text("weekly:\n  monday: hard\n")
    assert (
        current_context(TODAY, tmp_path / "a.csv", tmp_path / "p.yaml").bike_bonus_minutes == -15.0
    )
    (tmp_path / "p.yaml").write_text("weekly:\n  monday: easy\n")  # edited: cache must notice
    import os

    os.utime(tmp_path / "p.yaml", (1, 1))
    assert (
        current_context(TODAY, tmp_path / "a.csv", tmp_path / "p.yaml").bike_bonus_minutes == 15.0
    )


# ---- in the optimizer ------------------------------------------------------------------------

ROUTES = {
    "metro": {
        "id": "metro_live",
        "duration_minutes": 62,
        "cost_usd": 6.75,
        "segments": [
            {"mode": "walk", "duration_minutes": 9},
            {"mode": "metro", "duration_minutes": 45},
            {"mode": "walk", "duration_minutes": 8},
        ],
    },
    "drive": {
        "id": "drive_live",
        "duration_minutes": 32,
        "free_flow_minutes": 22,
        "cost_usd": 3.0,
        "segments": [{"mode": "drive", "duration_minutes": 32}],
    },
    "bike": {
        "id": "bike_live",
        "duration_minutes": 50,
        "cost_usd": 0.0,
        "segments": [{"mode": "bike", "duration_minutes": 50, "distance_miles": 10.0}],
    },
    "bike_metro": {
        "id": "bike_metro_live",
        "duration_minutes": 50,
        "cost_usd": 6.75,
        "segments": [
            {"mode": "bike", "duration_minutes": 12, "distance_miles": 2.0},
            {"mode": "metro", "duration_minutes": 32},
            {"mode": "walk", "duration_minutes": 6},
        ],
    },
}


def test_retime_uses_your_pace_and_keeps_the_original():
    out = RouteOptimizer._retime_for_pace(ROUTES["bike"], 10.0)  # 10 mi at 10 mph = 60 min
    assert out["duration_minutes"] == 60 and out["personal_pace_mph"] == 10.0
    assert out["segments"][0]["generic_minutes"] == 50
    assert ROUTES["bike"]["duration_minutes"] == 50  # input untouched
    bm = RouteOptimizer._retime_for_pace(ROUTES["bike_metro"], 20.0)  # 2 mi at 20 mph = 6 min
    assert bm["duration_minutes"] == 44 and bm["segments"][1]["duration_minutes"] == 32


def test_retime_ignores_segments_without_a_distance():
    r = {"duration_minutes": 30, "segments": [{"mode": "bike", "duration_minutes": 30}]}
    assert RouteOptimizer._retime_for_pace(r, 12.0)["duration_minutes"] == 30


def make(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "choice_log_path", str(tmp_path / "log.jsonl"))
    monkeypatch.setattr(settings, "choice_weights_path", str(tmp_path / "none.json"))
    monkeypatch.setattr(settings, "has_personal_bike", True)
    monkeypatch.setattr(settings, "use_training_context", True)
    monkeypatch.setattr(settings, "strava_export_path", str(tmp_path / "activities.csv"))
    monkeypatch.setattr(settings, "training_plan_path", str(tmp_path / "plan.yaml"))
    monkeypatch.setattr(
        mapping, "mapping_client", MagicMock(geocode=AsyncMock(return_value=(38.9, -77.2)))
    )
    monkeypatch.setattr(ti, "trip_incidents", AsyncMock(return_value=([], [])))
    opt = RouteOptimizer(engine="scored")

    async def details(mode, o, d):
        return ROUTES[mode]

    opt._get_route_details = details
    opt._get_weather_data = AsyncMock(
        return_value={
            "condition": "clear",
            "precipitation_probability": 0,
            "temperature_f": 60,
            "wind_speed_mph": 5,
        }
    )
    return opt


def bike_cost(out):
    return next(r["cost"] for r in out["decision"]["ranked"] if r["mode"] == "bike")


@pytest.mark.asyncio
async def test_easy_day_lowers_the_cost_of_riding_and_is_explained(monkeypatch, tmp_path):
    opt = make(monkeypatch, tmp_path)
    when = datetime(2026, 11, 16, 8, 0)  # Monday
    base = await opt._scored_route("a", "b", when, None)
    (tmp_path / "plan.yaml").write_text("weekly:\n  monday: easy\n")
    easy = await opt._scored_route("a", "b", when, None)
    assert bike_cost(easy) == pytest.approx(bike_cost(base) - 15.0)
    assert easy["training"]["planned"] == "easy"
    assert "Training:" in easy["reasoning"] and "easy session" in easy["reasoning"]


@pytest.mark.asyncio
async def test_your_pace_changes_the_bike_candidate(monkeypatch, tmp_path):
    opt = make(monkeypatch, tmp_path)
    # 6 rides at 4.5 m/s = 10.1 mph
    rows = [row(i, f"Nov {2 + i}, 2026, 7:30:00 AM", speed=4.5) for i in range(6)]
    write_csv(tmp_path / "activities.csv", rows)
    out = await opt._scored_route("a", "b", datetime(2026, 11, 16, 8, 0), None)
    bike = next(r for r in out["decision"]["ranked"] if r["mode"] == "bike")
    assert bike["minutes"] == round(10.0 / 10.1 * 60)  # 10 miles at your pace, not the API's 50
    assert out["training"]["bike_speed_mph"] == 10.1


@pytest.mark.asyncio
async def test_explicit_request_bonus_beats_the_plan(monkeypatch, tmp_path):
    opt = make(monkeypatch, tmp_path)
    (tmp_path / "plan.yaml").write_text("weekly:\n  monday: key\n")
    out = await opt._scored_route(
        "a", "b", datetime(2026, 11, 16, 8, 0), {"bike_bonus_minutes": 40}
    )
    base = await opt._scored_route(
        "a", "b", datetime(2026, 11, 16, 8, 0), {"bike_bonus_minutes": 1}
    )
    assert bike_cost(out) < bike_cost(base)


@pytest.mark.asyncio
async def test_unusable_training_files_never_block_a_recommendation(monkeypatch, tmp_path):
    opt = make(monkeypatch, tmp_path)
    (tmp_path / "activities.csv").write_bytes(b"\xff\xfe\x00bad")
    (tmp_path / "plan.yaml").write_text("weekly: [")
    out = await opt._scored_route("a", "b", datetime(2026, 11, 16, 8, 0), None)
    assert out["method"] == "scored" and out["training"]["bike_bonus_minutes"] == 0.0


@pytest.mark.asyncio
async def test_disabled_training_context_is_ignored(monkeypatch, tmp_path):
    opt = make(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "use_training_context", False)
    (tmp_path / "plan.yaml").write_text("weekly:\n  monday: easy\n")
    out = await opt._scored_route("a", "b", datetime(2026, 11, 16, 8, 0), None)
    assert out["training"]["bike_bonus_minutes"] == 0.0 and out["training"]["planned"] is None
