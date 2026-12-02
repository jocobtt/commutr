"""Main FastAPI application entry point."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from src.api import (
    analytics,
    cache,
    dashboard,
    history,
    llm_metrics,
    metrics,
    notifications,
    routes,
    sms_webhook,
    sse,
)
from src.config import settings
from src.middleware import RequestTrackingMiddleware
from src.middleware.rate_limiter import limiter, rate_limit
from src.utils.logging_config import configure_logging

# Configure structured logging based on environment
# Use JSON logs in production for better observability
json_logs = settings.log_format == "json" or settings.app_env == "production"
configure_logging(log_level=settings.log_level, json_logs=json_logs)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup and shutdown tasks."""
    logger.info("Starting Commutr application...")

    # Initialize Redis cache
    from src.services.cache import cache_service

    await cache_service.connect()

    # Initialize database
    from src.services.database import close_db, init_db

    await init_db()
    logger.info("Database initialized")

    # Initialize notification scheduler (never in demo mode: it would try to send real texts)
    from src.services.scheduler import commute_scheduler

    if not settings.demo_mode:
        commute_scheduler.start()
        logger.info("Commute notification scheduler started")

    # Check LLM agent health
    from src.services.llm_agent import agentic_llm

    llm_available = False if settings.demo_mode else await agentic_llm.health_check()
    if settings.demo_mode:
        logger.info("Demo mode: LLM fallback disabled; decisions come from the scoring model")
    elif llm_available:
        logger.info(f"Agentic LLM ({settings.llm_provider}/{settings.llm_model}) is available")
    else:
        logger.warning(
            f"Agentic LLM ({settings.llm_provider}) is NOT available - using fallback routing"
        )

    yield

    logger.info("Shutting down Commutr application...")

    # Stop scheduler
    if not settings.demo_mode:
        commute_scheduler.stop()
        logger.info("Scheduler stopped")

    # Disconnect from Redis
    await cache_service.disconnect()

    # Close database connections
    await close_db()
    logger.info("Database connections closed")


# Initialize FastAPI app
app = FastAPI(
    title="Commutr",
    description="DC Transit Route Optimizer - Real-time multi-modal commute routing",
    version="0.1.0",
    lifespan=lifespan,
)

# Attach limiter state and handlers
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Add middlewares (order matters: SlowAPI must wrap the app before other middleware)
app.add_middleware(SlowAPIMiddleware)
# Add request tracking middleware for trace IDs and structured logging
app.add_middleware(RequestTrackingMiddleware)

# Mount static files (create directory if it doesn't exist)
Path("static").mkdir(parents=True, exist_ok=True)
Path("templates").mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Initialize templates
templates = Jinja2Templates(directory="templates")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


# Include API routers
# Tiers: "paid" endpoints spend metered API quota (WMATA, weather, Mapbox, Twilio, the LLM);
# "admin" endpoints clear caches, reload prompts or export data. Each tier shares one per-IP
# budget (see RATE_LIMIT_* in .env.example). Everything else gets only the default limit.
paid = [Depends(rate_limit(settings.rate_limit_paid, "paid"))]
admin = [Depends(rate_limit(settings.rate_limit_admin, "admin"))]

app.include_router(routes.router, prefix="/api/v1", tags=["routes"])
app.include_router(history.router, tags=["history"])
app.include_router(sms_webhook.router, tags=["sms"], dependencies=paid)
app.include_router(notifications.router, tags=["notifications"], dependencies=paid)
app.include_router(dashboard.router, tags=["dashboard"])
app.include_router(sse.router, tags=["sse"])
app.include_router(metrics.router, tags=["metrics"], dependencies=admin)
app.include_router(llm_metrics.router, tags=["llm-metrics"], dependencies=admin)
app.include_router(cache.router, tags=["cache"], dependencies=admin)
app.include_router(analytics.router)

if settings.demo_mode:
    from src.api import demo as demo_api
    from src.demo import install as install_demo

    install_demo()
    app.include_router(demo_api.router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.main:app",
        host="0.0.0.0",
        port=settings.api_port,
        reload=settings.app_env == "development",
    )
