# Commutr

[![CI](https://github.com/jocobtt/commutr/actions/workflows/ci.yml/badge.svg)](https://github.com/jocobtt/commutr/actions/workflows/ci.yml)

**A commute planner for Washington, DC that lets a deterministic model make the decision and uses
an LLM only where it helps.**

Commutr builds real candidate routes (metro, bike, bike + metro, optionally driving) from live
WMATA, weather and mapping data, scores them with a small interpretable cost model, and explains
the choice in plain language. It also texts you before you leave.

| Clear weather: ride | Rain: riding is unsafe, so take Metro despite a delay |
|---|---|
| ![Bike recommended at 92%, compared with Metro and Bike + Metro](docs/images/demo-clear.jpg) | ![Metro recommended, with riding excluded as unsafe in rain](docs/images/demo-rain.jpg) |

<sub>Demo mode, with simulated weather, alerts and maps.</sub>

## What I found when I evaluated the LLM

The first version let a local LLM (Gemma, via Ollama) pick the route. Before trusting it I built
offline evals with an independent oracle (`eval/metro_graph.py`, a hand-written line table that
shares no data with production). Full write-ups are in [`eval/`](eval/).

| Measured on | Result |
|---|---|
| 40 random station pairs, valid metro lines named by Gemma alone | **4 / 40 (10%)** |
| Same scenarios, Gemma behind the guardrails | 40 / 40 (100%) |
| Same, with the line map added to the prompt, unguarded | 14 / 40 (35%) |
| 16 home-to-work scenarios across clear, rain, snow and storm, with or without alerts | picked **metro 16 / 16**, whatever the weather |

Two conclusions drove the design:

1. **Facts need to be computed and checked, not generated.** Line numbers and transfers now come
   from a station snapshot and a line network graph. Guardrails check what the model claims
   (outages, rain) against the tool data it collected, and the computed plan overrides the
   model's.
2. **Picking among a few routes with known times, costs and risks is a discrete-choice
   problem.** The model never weighed the tradeoff, so a transparent cost model now decides and
   the LLM is the next fallback level, not the first.

Details: [docs/SCORING_MODEL.md](docs/SCORING_MODEL.md).

## How a route is chosen

```
 WMATA (trains, incidents) ─┐
 Weather (NWS)             ─┤        ┌────────────────────────────────────┐
 Directions (Mapbox)       ─┼──▶ candidates (metro, bike, bike+metro, drive*)
 Station snapshot + lines  ─┤        │   real times, fares, transfers     │
 Strava export + plan**    ─┘        └──────────────────┬─────────────────┘
                                                        ▼
                         safety constraints (storm, snow, cold, wind exclude riding)
                                                        ▼
                    cost in equivalent minutes → softmax → ranked options + explanation
                                                        │
                      falls back to ▶ LLM agent ▶ heuristic ▶ default metro
 * opt-in (ALLOW_DRIVING)      ** optional, see docs/TRAINING_CONTEXT.md
```

- **Cost model** (`src/routing/scoring.py`): time, cost, transfers, lateness risk, weather
  exposure and mode preference, each in minutes. Safety is a hard constraint, not a weight.
- **Learns from you** (`src/routing/choice_model.py`, `scripts/fit_choice_model.py`): log what you
  actually did with `POST /api/v1/decisions/{id}/actual`, then fit the weights with the prior as a
  regulariser. It needs about 30 logged decisions before fitting is meaningful, so until then the
  defaults apply.
- **Training-aware biking** (optional): reads your own Strava bulk export, not the API, whose
  terms restrict AI use. See [docs/TRAINING_CONTEXT.md](docs/TRAINING_CONTEXT.md).
- **Trip-relevant alerts**: WMATA incidents are matched against the stations on your trip, so an
  alert on the other side of the system doesn't change your recommendation.

## Try it in a minute (no API keys)

Demo mode simulates WMATA, the weather and Mapbox, so you can run the real decision pipeline
offline. Everything after the data fetch is production code: candidate routes, safety
constraints, the cost model and the explanation.

```bash
git clone https://github.com/jocobtt/commutr.git && cd commutr && uv sync
DEMO_MODE=true uv run uvicorn src.main:app

# in another terminal: ask for a route, then change the weather and ask again
curl -s -X POST localhost:8000/api/v1/routes -H 'content-type: application/json' \
  -d '{"origin": "Vienna Metro Station", "destination": "Reston Town Center"}'
curl -s -X POST localhost:8000/api/v1/demo/scenario -H 'content-type: application/json' \
  -d '{"weather": "rain"}'          # clear | rain | snow | storm | cold | windy
curl -s -X POST localhost:8000/api/v1/demo/scenario -H 'content-type: application/json' \
  -d '{"alerts": true}'             # an Orange Line delay on the Vienna branch
```

Or use the web page, which has switches for the weather and the rail delay:

```bash
cd frontend && npm ci && npm run dev   # http://localhost:3000
```

Clear weather picks the bike (about 56 min, 92% confidence). Turn on the alert in clear weather and
Metro's probability falls further, with "risk of being late" in the explanation. Rain rules the bike
out as unsafe, so Metro is picked, delay or not.

Limits of the demo: places must be a Metro station or one of a few built-in landmarks (Reston
Town Center, Tysons Corner Center, Georgetown, ...); travel times for bike, drive and walk are
straight-line estimates, not a routing engine; the LLM fallback and the text-message scheduler are
off. Details in [`src/demo/`](src/demo/).

## Quick start (live data)

Requires Python 3.11+, [uv](https://github.com/astral-sh/uv), and API keys for WMATA and Mapbox
(both have free tiers). Weather uses the National Weather Service and needs no key. An LLM is
optional: install [Ollama](https://ollama.com) to use the LLM fallback level.

```bash
git clone https://github.com/jocobtt/commutr.git
cd commutr
uv sync
cp .env.example .env          # add WMATA_API_KEY and MAPS_API_KEY, set HOME/WORK_ADDRESS
uv run uvicorn src.main:app --reload
```

Interactive API docs are at <http://localhost:8000/docs>. For the web page, run
`cd frontend && npm ci && npm run dev` and open <http://localhost:3000>.

```bash
curl -X POST localhost:8000/api/v1/routes -H 'content-type: application/json' \
  -d '{"origin": "Vienna Metro Station", "destination": "Reston Town Center"}'
```

### Tests and evals

```bash
uv run pytest                      # ~500 tests, a few seconds, no network, no API keys
uv run pytest --live               # also runs tests that need Ollama and real keys
uv run python eval/smoke.py        # invariants over 11,664 scenario combinations
uv run python eval/scoring_eval.py # scoring model on the baseline scenarios
```

Unit tests never touch the network: a fixture blocks real HTTP in any test not marked `live`.

## Configuration

Everything is in `.env` (see [.env.example](.env.example), which documents each setting).
The ones that matter most:

| Setting | Purpose |
|---|---|
| `WMATA_API_KEY`, `MAPS_API_KEY` | live transit data and directions |
| `HOME_ADDRESS`, `WORK_ADDRESS` | your commute |
| `DECISION_ENGINE` | `scored` (default) or `llm` |
| `ALLOW_DRIVING` | include driving as an option (off by default) |
| `DEMO_MODE` | simulate WMATA, weather and Mapbox: no keys, no network |
| `RATE_LIMIT_*` | per-IP limits: a default, plus shared budgets for paid and admin endpoints |
| `PREFERRED_MODES`, `MAX_COMMUTE_TIME_MINUTES` | preferences and limits |
| `USE_TRAINING_CONTEXT`, `STRAVA_EXPORT_PATH` | training-aware biking |
| `ENABLE_SMS_NOTIFICATIONS` + Twilio keys | morning and evening texts |

`.env` and `data/` are gitignored. Nothing personal is committed.

## Project layout

```
src/
  routing/     scoring.py, choice_model.py, optimizer.py: candidates, cost model, fallback chain
  services/    WMATA, weather, mapping, line_network, incident_relevance, guardrails,
               llm_agent, training, ...
  api/         FastAPI routers (routes, decisions, notifications, history, metrics)
  models/      SQLAlchemy models (alembic/ holds migrations)
eval/          LLM baseline, scoring eval, smoke invariants and their written results
scripts/       fit_choice_model.py, refresh_wmata_stations.py, training_status.py
frontend/      React page over the API
docs/          design and how-to notes
```

## Documentation

| Page | Covers |
|---|---|
| [Scoring model](docs/SCORING_MODEL.md) | how a route is chosen, and why not by the LLM |
| [LLM fallback](docs/LLM_FALLBACK.md) | the agent and its guardrails |
| [Evaluations](eval/README.md) | what is measured and how to rerun it |
| [Training context](docs/TRAINING_CONTEXT.md) | Strava-aware biking |
| [Development](docs/DEVELOPMENT.md) | tests, database, cache, API, text messages |
| [Deployment](docs/DEPLOYMENT.md) | Docker, Raspberry Pi, and what not to expose |

## Status

This is a working personal project, not a product. What exists, works and is tested: computed
routes, the scoring engine, guardrails, trip-aware alerts, decision logging and fitting, and the
evals. What doesn't yet:

- the weights haven't been fit on real data yet (needs a few weeks of logged choices)
- no authentication: put it behind a proxy or VPN, or keep it local, before exposing it
- tolls and parking aren't costed (only matters if driving is enabled)

The working list is in [docs/ROADMAP.md](docs/ROADMAP.md).

## License

[MIT](LICENSE)
