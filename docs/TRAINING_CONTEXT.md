# Training-aware biking

The route model can use two things from your training: **how fast you really ride** and **whether
riding today is a good idea**. Both are optional and both stay on your machine.

## Where the data comes from

Your own Strava **bulk export**, not the Strava API.

1. Strava > Settings > My Account > Download or Delete Your Account > Get Started > Request Your Archive.
2. Unzip the email's download and copy `activities.csv` to `data/strava/activities.csv`
   (`data/` is git-ignored).
3. Check what was read: `uv run python scripts/training_status.py`

Why not the API: Strava's API agreement (revised since late 2024) restricts using API data with AI
or machine learning, in wording that is vague enough to be read broadly, and it has been tightened
again since. Your export is your own data and is not governed by that agreement. Everything here is
plain statistics and fixed rules anyway: no model is trained on it and nothing is sent to an LLM or
any outside service. If you later want a live connection, read the current agreement first and ask
Strava in writing if unsure.

## What it computes (`src/services/training.py`)

- **Riding pace**: the median moving speed of your last 120 days of outdoor rides (your
  commute-flagged rides if there are at least 5, else all rides; needs at least 5; ignores values
  outside 6-25 mph). If you have fewer than 5 rides in that window it falls back to your whole
  history and says so in the explanation. Ride segments are then timed at this pace (distance / pace) instead of the
  mapping API's generic cycling speed.
- **Load ratio**: moving minutes in the last 7 days over the 28-day weekly average, across all
  activity types. Needs about 10 days of history.
- **Riding bonus** (minutes of benefit, clamped to +/-30), from fixed rules:

| situation | adjustment |
|---|---|
| easy session planned today | +15 |
| moderate | 0 |
| hard session planned | -15 |
| key session (race, long ride) planned | -25 |
| rest day | -10 |
| key session tomorrow (and today is not rest) | -10 |
| load ratio above 1.5 (spike) | -15 |
| load ratio below 0.8 | +5 |

The bonus feeds the `bike_bonus` term of the scoring model, so it can tip a close call toward or
away from riding. It never overrides the safety limits (storm, snow, heavy rain, under 20F, over
30 mph wind). The reasons appear in the recommendation's explanation.

## The plan file (optional)

`data/training_plan.yaml`: a weekday default and date overrides. Values: `rest`, `easy`,
`moderate`, `hard`, `key`.

```yaml
weekly:
  monday: easy
  tuesday: hard
  wednesday: easy
  thursday: moderate
  friday: rest
  saturday: key
dates:
  2026-11-21: rest     # travelling
```

Strava does not expose planned workouts, so the plan is yours to write (intervals.icu or
TrainingPeaks could provide it later).

## Settings

`USE_TRAINING_CONTEXT=true|false`, `STRAVA_EXPORT_PATH`, `TRAINING_PLAN_PATH`. A request can
override the bonus with `bike_bonus_minutes` in its preferences.

## Limits

- The export is a snapshot; re-download it to refresh (monthly is plenty for pace).
- Load is moving time, not effort: a hard 40 minutes counts the same as an easy 40.
- Column layouts differ slightly between exports; the reader finds columns by name and skips rows
  it cannot parse. Run `training_status.py` once on your real file to confirm it read what you expect.
