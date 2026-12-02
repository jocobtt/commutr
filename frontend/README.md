# Commutr frontend

A small React + TypeScript + Tailwind page over the backend API: ask for a route, see the options
the scoring model compared and why it chose one, and check current rail alerts. When the backend
runs with `DEMO_MODE=true`, it also shows controls for the simulated weather and rail delay.

```bash
# terminal 1, from the repository root
DEMO_MODE=true uv run uvicorn src.main:app

# terminal 2
cd frontend
npm ci
npm run dev        # http://localhost:3000, proxies /api to localhost:8000
```

`npm run build` type-checks and builds to `dist/`; `npm run lint` runs ESLint.
`Dockerfile` and `nginx.conf` serve the build and proxy `/api` to a `commutr-api` service.
