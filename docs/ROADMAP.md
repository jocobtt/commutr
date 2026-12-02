# Roadmap

Open work only. Last updated 2026-12-02.

## Before any public hosting

- [ ] Authentication for admin and write endpoints (cache, prompt reload, exports, preferences, history, scheduler tests)
- [ ] Validate Twilio's request signature on `/api/v1/sms/*`
- [ ] Make demo scenario switches per visitor (they are shared by everyone now)
- [ ] Demo mode should never read real activity data (turn the training context off there)
- [ ] Re-verify the Docker and ARM files; fix the unsupported `openai` default in `docker-compose.arm.yml`

## Route quality

- [ ] Record real choices for a few weeks, then fit the weights (needs 30+) and compare them with the defaults
- [ ] Learn lateness probabilities from outcomes
- [ ] Log recommended against actual route and time, and report accuracy
- [ ] Incident relevance: handle direction-specific alerts and alerts that name no stations
- [ ] Geocoding of bare place names: offer candidates and confirm with the user
- [ ] Geocode each address once per request, not once per candidate
- [ ] Cost tolls and parking (only matters with driving enabled)

## Training-aware biking

- [ ] Run `scripts/training_status.py` on a real Strava export to confirm the columns parse
- [ ] A real bike route for the commute (W&OD Trail, Mapbox cycling profile)
- [ ] Pace by terrain and temperature
- [ ] Read the training plan from intervals.icu or TrainingPeaks

## Features

- [ ] Let the LLM do only soft work: turn "I'm wiped today" into preference adjustments, read alert text
- [ ] Calendar-aware leave-by time
- [ ] Departure alerts by text message

## Code health

- [ ] Replace the South Arlington to Reston helper (`wmata_helpers.py`), still used for departure times and by the agent
- [ ] Split `llm_agent.py` and `notifications.py`; delete commented-out code
- [ ] Remove unused code (`utils/confidence.py`) and retire the old page served at `/`
- [ ] End-to-end test for notification route options
- [ ] Reduce the LLM agent's run time (about 2 minutes locally)

## Portfolio

- [ ] Short decision records (deterministic core, independent oracle for evals)
- [ ] Confirm CI is green after the next push
- [ ] Add the `WMATA_API_KEY` repository secret for the station drift check
