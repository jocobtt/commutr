"""Request tracking middleware for trace IDs and structured logging."""

import contextvars
import logging
import time
import uuid
from collections.abc import Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger(__name__)

# Context variable for storing trace ID across async calls
trace_id_context: contextvars.ContextVar[str] = contextvars.ContextVar("trace_id", default=None)


def get_trace_id() -> str | None:
    """Get current trace ID from context.

    Returns:
        Current trace ID or None if not set
    """
    return trace_id_context.get()


def set_trace_id(trace_id: str):
    """Set trace ID in context.

    Args:
        trace_id: Trace ID to set
    """
    trace_id_context.set(trace_id)


class RequestTrackingMiddleware(BaseHTTPMiddleware):
    """Middleware to track requests with trace IDs and structured logging."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Process request with trace ID and timing.

        Args:
            request: Incoming request
            call_next: Next middleware/handler

        Returns:
            Response with trace ID header
        """
        # Generate or extract trace ID
        trace_id = request.headers.get("X-Trace-ID") or str(uuid.uuid4())
        set_trace_id(trace_id)

        # Track request start time
        start_time = time.time()

        # Log request start with structured data
        logger.info(
            "Request started",
            extra={
                "trace_id": trace_id,
                "method": request.method,
                "path": request.url.path,
                "client_ip": request.client.host if request.client else None,
                "user_agent": request.headers.get("user-agent"),
            },
        )

        # Process request
        try:
            response = await call_next(request)

            # Calculate latency
            latency_ms = (time.time() - start_time) * 1000

            # Log successful request completion
            logger.info(
                "Request completed",
                extra={
                    "trace_id": trace_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "latency_ms": round(latency_ms, 2),
                },
            )

            # Add trace ID to response headers
            response.headers["X-Trace-ID"] = trace_id

            return response

        except Exception as e:
            # Calculate latency even for errors
            latency_ms = (time.time() - start_time) * 1000

            # Log error with structured data
            logger.error(
                "Request failed",
                extra={
                    "trace_id": trace_id,
                    "method": request.method,
                    "path": request.url.path,
                    "error": str(e),
                    "error_type": type(e).__name__,
                    "latency_ms": round(latency_ms, 2),
                },
                exc_info=True,
            )

            raise
