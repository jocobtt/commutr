# How routes are chosen

commutr picks between a handful of **computed** routes (metro, drive, bike, bike + metro) with a
small, interpretable cost model, and uses the LLM only as a fallback. This page is the design and
the reasons for it.

## Why not let the LLM decide

Measured, not assumed (`eval/BASELINE_LLM*.md`): on 16 realistic Vienna to Reston scenarios the
local Gemma model picked metro in 16 of 16 whatever the weather or alerts, and named valid metro
lines 0 of 16 times unaided. Guardrails fix the lines, but they cannot make a model weigh a
tradeoff it does not weigh. Choosing among a few routes with known times, costs and risks is a
discrete-choice problem, which has a standard, transparent solution.

## The model (`src/routing/scoring.py`)

Each candidate gets a cost in **equivalent minutes**, a weighted sum of features:

| feature | meaning | default weight |
|---|---|---|
| minutes | door-to-door time | 1.0 |
| dollars | fare, fuel and wear | 2.4 min per $ (a $25/hour value of time) |
| transfers | line changes | 4 min each |
| late_prob | P(late) x | 40 min |
| rain / cold / wind exposure | outdoor minutes x intensity | 0.5 / 0.3 / 0.3 |
| pref_rank | position in your preferred modes | 1.5 min per rank (`MODE_PREFERENCE_MINUTES`) |
| bike_effort | minutes pedalling | 0.15 |
| bike_bonus | training hook: benefit of riding today | -1.0 |

`P(option) = softmax(-cost / 5 min)`. The probability is the model's confidence, and the cost
difference to the runner-up drives the plain-language explanation.

**Safety is a constraint, not a trade-off.** Storm, snow, heavy rain, below 20F and above 30 mph
wind exclude riding before any scoring. Over-limit commute time excludes an option too. The same
weather table backs the LLM guardrails.

**Lateness** is a prior per mode: metro gets a large bump if a live alert touches this trip's
stations (see `incident_relevance.py`), driving grows with congestion over free-flow time,
riding rises in rain, and slack before the deadline shrinks every risk.

## Training context

With your Strava bulk export and an optional plan file, riding is timed at your real pace and the
`bike_bonus` term reflects today's planned session and recent load. Details, rules and the reason
it uses the export and not the API: [TRAINING_CONTEXT.md](TRAINING_CONTEXT.md).

## Candidates are real

Each candidate is a route the optimizer already computes: metro and bike + metro from the WMATA
line network and station-to-station times, drive and bike from the directions API. Routes that
fell back to a template are not scored.

## Learning your weights (`src/routing/choice_model.py`)

Every scored recommendation is logged (features only, never addresses) to `data/choice_log.jsonl`
with an id. Record what you actually did with `POST /api/v1/decisions/{id}/actual`. Then:

    uv run python scripts/fit_choice_model.py --save

fits a conditional logit with an L2 prior toward the defaults: `beta = prior x exp(theta)`, so
weights never flip sign, features that never vary stay put, and a small log barely moves anything.
It refuses to fit below 30 decisions. Fitted weights (`data/choice_weights.json`) replace the
defaults automatically. Pure Python, no new dependencies.

## Checking it (`eval/`)

- `eval/smoke.py` (CI): over 11,664 condition combinations the model never picks a mode an
  independent safety oracle forbids, probabilities sum to 1, terms sum to cost, more rain never
  lowers an exposed option's cost, and decisions are deterministic.
- `eval/scoring_eval.py` (CI) writes `eval/SCORING_RESULTS.md`: the 16 baseline scenarios under two
  weight profiles, how alerts move P(metro), and breakeven tables (tolls and parking, congestion,
  temperature).
- `tests/test_scoring.py`, `test_choice_model.py`, `test_scored_route.py`, `test_decision_api.py`.

## Known limits

- Default weights are priors, not measurements of you. Driving is not a candidate unless
  `ALLOW_DRIVING=true` (or a request sets `allow_driving`), since it usually is not a real option; if
  you enable it, it will usually win on time, so raise `MODE_PREFERENCE_MINUTES` or fit your own.
- Fuel and wear are counted; tolls and parking are not (they are not in the data).
- Lateness probabilities are priors, not learned from outcomes yet.
- Biking time uses your own pace when a Strava export is present (see TRAINING_CONTEXT.md), else the directions API's generic pace.
