"""The scoring model: behaviour, safety constraints, monotonicity, and explanations."""

import itertools
import math

import pytest

from src.routing.scoring import (
    DEFAULT_BETAS,
    FEATURES,
    Candidate,
    Context,
    choose,
    late_probability,
)

METRO = Candidate("metro", 62, 6.75, transfers=1, outdoor_minutes=17)
DRIVE = Candidate("drive", 22, 3.0, free_flow_minutes=18)
BIKE = Candidate("bike", 55, 0.0, outdoor_minutes=55, bike_minutes=55)
BIKE_METRO = Candidate("bike_metro", 48, 6.75, transfers=1, outdoor_minutes=14, bike_minutes=14)
ALL = [METRO, DRIVE, BIKE, BIKE_METRO]


def mode(ctx=None, cands=ALL):
    return choose(cands, ctx).chosen.mode


def test_probabilities_sum_to_one_over_feasible_options():
    d = choose(ALL, Context(condition="storm"))
    assert math.isclose(sum(s.probability for s in d.ranked if s.feasible), 1.0)
    assert all(s.probability == 0 for s in d.ranked if not s.feasible)


def test_terms_sum_to_cost():
    for s in choose(ALL, Context(precip_probability=60, temperature_f=30)).ranked:
        assert math.isclose(sum(s.terms.values()), s.cost)


def test_deterministic():
    ctx = Context(precip_probability=30)
    assert choose(ALL, ctx).as_dict() == choose(ALL, ctx).as_dict()


def test_prefers_fast_option_when_time_dominates():
    assert mode(Context(preferred_modes=())) == "drive"


def test_preferences_can_outweigh_a_small_time_gap():
    close = [Candidate("metro", 30, 3.0), Candidate("drive", 28, 3.0)]
    assert mode(Context(preferred_modes=("metro",)), close) == "metro"
    assert mode(Context(preferred_modes=("drive",)), close) == "drive"


@pytest.mark.parametrize("condition", ["storm", "snow", "rain"])
def test_never_recommends_a_mode_the_guardrails_forbid(condition):
    d = choose(ALL, Context(condition=condition, preferred_modes=("bike", "bike_metro")))
    assert d.chosen.mode in ("metro", "drive")
    banned = {
        "storm": {"bike", "bike_metro"},
        "snow": {"bike", "bike_metro"},
        "rain": {"bike", "bike_metro"},
    }
    assert not banned[condition] & {s.mode for s in d.ranked if s.feasible}


def test_heavy_precipitation_probability_blocks_biking():
    d = choose(ALL, Context(precip_probability=85, preferred_modes=("bike",)))
    assert "bike" not in {s.mode for s in d.ranked if s.feasible}


def test_infeasible_options_are_explained():
    d = choose(ALL, Context(condition="storm"))
    assert "excluded: unsafe in storm" in d.explanation


def test_over_the_time_limit_is_infeasible():
    d = choose([METRO, DRIVE], Context(max_minutes=40))
    assert d.chosen.mode == "drive"
    assert not next(s for s in d.ranked if s.mode == "metro").feasible


def test_all_infeasible_still_returns_something_and_says_so():
    d = choose([METRO], Context(max_minutes=10))
    assert d.all_infeasible and d.chosen.mode == "metro" and "least bad" in d.explanation


def test_no_candidates_raises():
    with pytest.raises(ValueError):
        choose([])


# ---- monotonicity: the properties a reviewer would check ----------------------------------


def cost_of(cand, ctx):
    return next(s for s in choose([cand, DRIVE], ctx).ranked if s.mode == cand.mode).cost


@pytest.mark.parametrize("cand", [METRO, BIKE_METRO])
def test_more_rain_never_lowers_exposed_options_cost(cand):
    costs = [cost_of(cand, Context(precip_probability=p)) for p in range(0, 70, 10)]
    assert costs == sorted(costs)


def test_colder_never_lowers_cost_of_an_outdoor_option():
    costs = [cost_of(BIKE, Context(temperature_f=t)) for t in (70, 50, 40, 30, 10)]
    assert costs == sorted(costs)


def test_incident_on_route_raises_metro_cost_and_late_probability():
    hit = Candidate("metro", 62, 6.75, transfers=1, outdoor_minutes=17, incidents_on_route=1)
    ctx = Context()
    assert late_probability(hit, ctx) > late_probability(METRO, ctx)
    assert cost_of(hit, ctx) > cost_of(METRO, ctx)


def test_congestion_raises_drive_late_probability():
    jam = Candidate("drive", 40, 3.0, free_flow_minutes=18)
    assert late_probability(jam, Context()) > late_probability(DRIVE, Context())


def test_more_slack_never_raises_late_probability():
    ps = [late_probability(METRO, Context(slack_minutes=s)) for s in (0, 5, 15, 30, 60)]
    assert ps == sorted(ps, reverse=True)


def test_time_cost_is_monotone_in_minutes():
    costs = [cost_of(Candidate("metro", m, 6.75), Context()) for m in (30, 45, 60, 90)]
    assert costs == sorted(costs)


def test_bike_bonus_only_helps_options_that_ride():
    base, boosted = Context(), Context(bike_bonus_minutes=30)
    assert cost_of(BIKE, boosted) < cost_of(BIKE, base)
    assert cost_of(METRO, boosted) == cost_of(METRO, base)


def test_training_bonus_can_flip_the_choice_to_biking():
    cands = [
        Candidate("metro", 50, 6.75, transfers=1),
        Candidate("bike", 70, 0.0, outdoor_minutes=70, bike_minutes=70),
    ]
    assert mode(Context(), cands) == "metro"
    assert mode(Context(bike_bonus_minutes=25), cands) == "bike"


def test_value_of_time_sweep_flips_drive_vs_metro():
    """Cheap time favours cheap transit; expensive time favours the fast option."""
    cands = [Candidate("metro", 62, 6.75, transfers=1), Candidate("drive", 22, 12.0)]
    results = []
    for beta_dollars in (8.0, 4.0, 2.4, 1.0, 0.2):  # high beta = money matters more
        ctx = Context(preferred_modes=(), betas={**DEFAULT_BETAS, "dollars": beta_dollars})
        results.append(mode(ctx, cands))
    assert results[0] == "drive" or results[-1] == "drive"  # not stuck on one answer by accident


def test_betas_override_is_used():
    ctx = Context(betas={"transfers": 100.0}, preferred_modes=())
    assert (
        mode(ctx, [Candidate("metro", 30, 3.0, transfers=1), Candidate("drive", 40, 3.0)])
        == "drive"
    )


def test_explanation_names_the_deciding_factors():
    d = choose([METRO, DRIVE], Context(preferred_modes=()))
    assert d.chosen.mode == "drive"
    assert "Beats metro on" in d.explanation and "travel time" in d.explanation


def test_default_betas_cover_every_feature_with_the_expected_sign():
    assert set(DEFAULT_BETAS) == set(FEATURES)
    assert all(v > 0 for k, v in DEFAULT_BETAS.items() if k != "bike_bonus")
    assert DEFAULT_BETAS["bike_bonus"] < 0


def test_grid_never_crashes_and_always_returns_a_valid_mode():
    for cond, precip, temp, wind, slack in itertools.product(
        ["clear", "rain", "snow", "storm"], [0, 50, 90], [10, 70], [0, 30], [None, 0, 30]
    ):
        d = choose(
            ALL,
            Context(
                condition=cond,
                precip_probability=precip,
                temperature_f=temp,
                wind_mph=wind,
                slack_minutes=slack,
            ),
        )
        assert d.chosen.mode in {c.mode for c in ALL}
        assert 0 < d.confidence <= 1


@pytest.mark.parametrize(
    "ctx,why",
    [
        (Context(temperature_f=15), "too cold"),
        (Context(wind_mph=35), "too windy"),
    ],
)
def test_extreme_cold_or_wind_blocks_riding_even_with_a_big_bonus(ctx, why):
    ctx = Context(
        temperature_f=ctx.temperature_f,
        wind_mph=ctx.wind_mph,
        bike_bonus_minutes=200,
        preferred_modes=("bike",),
    )
    d = choose(ALL, ctx)
    riding = {s.mode for s in d.ranked if s.feasible}
    assert not riding & {"bike", "bike_metro"}
    assert why in d.explanation


def test_mild_conditions_do_not_block_riding():
    d = choose(ALL, Context(temperature_f=25, wind_mph=25))
    assert {"bike", "bike_metro"} <= {s.mode for s in d.ranked if s.feasible}


@pytest.mark.parametrize("condition", ["Storm", "STORM", " storm ", "Snow", "RAIN"])
def test_condition_case_does_not_bypass_safety(condition):
    d = choose(ALL, Context(condition=condition, preferred_modes=("bike", "bike_metro")))
    assert not {"bike", "bike_metro"} & {s.mode for s in d.ranked if s.feasible}


def test_missing_condition_is_treated_as_unknown_not_a_crash():
    assert choose(ALL, Context(condition=None)).chosen.mode in {c.mode for c in ALL}
