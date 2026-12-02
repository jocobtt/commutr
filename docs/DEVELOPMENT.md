# Development

Setup and a first run are in the [README](../README.md). This page covers working on the code.

## Tests

```bash
uv run pytest           # offline: no network, no API keys
uv run pytest --live    # adds tests that need Ollama and real keys
```

A fixture in `tests/conftest.py` blocks real HTTP in every test not marked `live`. Tests default to
`DECISION_ENGINE=llm` and write the choice log to a temporary directory; tests of the scoring engine
ask for it explicitly (`RouteOptimizer(engine="scored")`).

## Evals

Offline checks that run in CI are `eval/smoke.py` and `eval/scoring_eval.py`. See
[eval/README.md](../eval/README.md).

## Lint and CI

```bash
uv run pre-commit run --all-files    # ruff, file checks, bandit
cd frontend && npm run lint && npm run build
```

CI (`.github/workflows/ci.yml`) runs these plus the tests and offline evals.

## Database

SQLite through async SQLAlchemy, at `DATABASE_URL` (default `data/commutr.db`). Tables are created
at startup.

| Table | Holds |
|---|---|
| `route_recommendations` | what was recommended |
| `route_history` | trips taken, predicted and actual duration |
| `route_feedback` | ratings and delay causes |

Schema changes go through Alembic:

```bash
uv run alembic revision --autogenerate -m "describe the change"
uv run alembic upgrade head
```

## Cache

Redis is optional: if it is unreachable, the app logs an error and runs without caching.
`docker compose up -d redis` starts one. TTLs are the `CACHE_*_TTL_SECONDS` settings in
`src/config.py`. `GET /api/v1/cache/stats` shows hit rates.

## API

With the server running, <http://localhost:8000/docs> lists every endpoint. The main ones:

| Endpoint | Purpose |
|---|---|
| `POST /api/v1/routes` | recommend a route |
| `POST /api/v1/decisions/{id}/actual` | record what you actually did |
| `GET /api/v1/disruptions` | current rail alerts |
| `/api/v1/history`, `/api/v1/analytics` | past trips and patterns |
| `/api/v1/metrics`, `/api/v1/llm` | route and LLM metrics |

None of them require authentication.

## Text messages

With `ENABLE_SMS_NOTIFICATIONS=true` and the Twilio settings filled in, a scheduler texts a morning
and evening recommendation at `MORNING_NOTIFICATION_TIME` and `EVENING_NOTIFICATION_TIME`.
`POST /api/v1/scheduler/test/morning` (or `/evening`) sends one now. Replies such as `9:10` can be
recorded as arrival times through the webhooks under `/api/v1/sms/`.

## Station data

Metro lines and stations come from a committed snapshot, `src/services/wmata_stations.json`:

```bash
uv run python scripts/refresh_wmata_stations.py --check   # has WMATA changed?
uv run python scripts/refresh_wmata_stations.py           # rewrite the snapshot
```
