# Deployment

Commutr is a single-user app **without authentication**. Run it on your own machine or reach it over
a private network such as [Tailscale](https://tailscale.com). Do not expose it to the public
internet as it is: anyone could read your trip history, clear caches or trigger text messages.

The container files below have not been re-verified against the current code.

## Docker Compose

```bash
cp .env.example .env     # add your keys
docker compose up -d     # API on :8000, web page on :3000, Redis
```

For the LLM fallback with Ollama running on the host, set
`LLM_BASE_URL=http://host.docker.internal:11434`. This setup does not mount `data/`, so history is
lost when the API container is replaced.

## Raspberry Pi or Jetson Nano

```bash
./deploy/setup-arm.sh    # installs Docker if needed, then builds and starts the API
```

It uses `docker-compose.arm.yml`, which keeps `data/` and `logs/` on the device. That file defaults
`LLM_PROVIDER` to `openai`, which the LLM agent does not support: set `LLM_PROVIDER=ollama` and point
`LLM_BASE_URL` at a machine running Ollama, or rely on the scoring model alone.

To start on boot, edit the paths in `deploy/systemd/commutr.service`, copy it to
`/etc/systemd/system/`, then run `sudo systemctl enable --now commutr`.

## Behind a reverse proxy

Start uvicorn with `--proxy-headers`, or every client shares one rate limit.

## Twilio replies

Receiving replies means exposing `/api/v1/sms/*` to Twilio over HTTPS. The app does not yet validate
Twilio's request signature, so treat those endpoints as open to anyone who finds the URL.
