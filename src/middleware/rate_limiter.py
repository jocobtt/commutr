"""Rate limiting.

Two layers, both keyed by client IP:

* ``limiter`` (slowapi): a default limit for every endpoint, plus the per-endpoint
  ``@limiter.limit`` decorators in ``src/api/routes.py``.
* ``rate_limit(...)``: a FastAPI dependency attached to a whole router in ``src/main.py`` so every
  endpoint in that tier shares one budget (e.g. everything that spends Mapbox or Twilio quota).
"""

import time

from fastapi import HTTPException, Request, status
from limits import parse
from limits.storage import MemoryStorage
from limits.strategies import MovingWindowRateLimiter
from slowapi import Limiter
from slowapi.util import get_remote_address

from src.config import settings

limiter = Limiter(
    key_func=get_remote_address,
    default_limits=[settings.rate_limit_default],
    enabled=settings.rate_limit_enabled,
)

_strategy = MovingWindowRateLimiter(MemoryStorage())


def rate_limit(spec: str, scope: str):
    """Build a dependency that allows ``spec`` (e.g. ``"10/minute"``) per client IP across ``scope``.

    Raises HTTP 429 with a ``Retry-After`` header when the budget is spent. ``spec`` is parsed
    eagerly so a typo in configuration fails at startup, not on the first request.
    """
    item = parse(spec)

    async def dependency(request: Request) -> None:
        if not settings.rate_limit_enabled:
            return
        key = get_remote_address(request)
        if _strategy.hit(item, scope, key):
            return
        reset = _strategy.get_window_stats(item, scope, key).reset_time
        retry_after = max(1, int(reset - time.time()) + 1)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded ({spec}). Try again in {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )

    return dependency
