"""Structured logging configuration for agentic systems observability."""

import json
import logging
import sys
from datetime import datetime
from typing import Any

from src.config import settings


class StructuredFormatter(logging.Formatter):
    """JSON formatter for structured logging with trace IDs."""

    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON with structured fields.

        Args:
            record: Log record to format

        Returns:
            JSON-formatted log string
        """
        from datetime import UTC

        # Base log data
        log_data = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Add trace ID if available in extra
        if hasattr(record, "trace_id"):
            log_data["trace_id"] = record.trace_id

        # Add all extra fields
        for key, value in record.__dict__.items():
            if key not in [
                "name",
                "msg",
                "args",
                "created",
                "filename",
                "funcName",
                "levelname",
                "levelno",
                "lineno",
                "module",
                "msecs",
                "message",
                "pathname",
                "process",
                "processName",
                "relativeCreated",
                "thread",
                "threadName",
                "exc_info",
                "exc_text",
                "stack_info",
            ]:
                log_data[key] = self._serialize_value(value)

        # Add exception info if present
        if record.exc_info:
            log_data["exception"] = {
                "type": record.exc_info[0].__name__ if record.exc_info[0] else None,
                "message": str(record.exc_info[1]) if record.exc_info[1] else None,
                "traceback": self.formatException(record.exc_info),
            }

        # Add file location for debugging
        log_data["source"] = {
            "file": record.pathname,
            "function": record.funcName,
            "line": record.lineno,
        }

        return json.dumps(log_data)

    def _serialize_value(self, value: Any) -> Any:
        """Serialize values for JSON output.

        Args:
            value: Value to serialize

        Returns:
            JSON-serializable value
        """
        # Handle datetime objects
        if isinstance(value, datetime):
            return value.isoformat()

        # Handle sets
        if isinstance(value, set):
            return list(value)

        # Try to convert to string if not serializable
        try:
            json.dumps(value)
            return value
        except (TypeError, ValueError):
            return str(value)


def configure_logging(
    log_level: str | None = None,
    json_logs: bool = False,
):
    """Configure application-wide logging.

    Args:
        log_level: Logging level (default: from settings)
        json_logs: Use JSON structured logging (default: False, use for production)
    """
    level = log_level or settings.log_level
    level_value = getattr(logging, level.upper(), logging.INFO)

    # Create root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level_value)

    # Remove existing handlers
    root_logger.handlers.clear()

    # Create console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level_value)

    # Use JSON formatter for structured logs, otherwise human-readable
    if json_logs:
        formatter = StructuredFormatter()
    else:
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # Suppress noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("litellm").setLevel(logging.WARNING)

    # Log configuration
    if json_logs:
        root_logger.info(
            "Logging configured",
            extra={
                "log_level": level,
                "format": "json",
                "environment": settings.app_env,
            },
        )
    else:
        root_logger.info(f"Logging configured: level={level}, format=human-readable")


def get_logger_with_trace(name: str) -> logging.LoggerAdapter:
    """Get a logger that automatically includes trace ID in all logs.

    Args:
        name: Logger name (typically __name__)

    Returns:
        LoggerAdapter that adds trace_id to all log records
    """
    logger = logging.getLogger(name)

    class TraceAdapter(logging.LoggerAdapter):
        """Logger adapter that adds trace_id to extra fields."""

        def process(self, msg, kwargs):
            """Add trace_id to extra fields.

            Args:
                msg: Log message
                kwargs: Keyword arguments

            Returns:
                Tuple of (msg, kwargs) with trace_id added
            """
            # Import here to avoid circular dependency
            from src.middleware.request_tracking import get_trace_id

            trace_id = get_trace_id()

            if "extra" not in kwargs:
                kwargs["extra"] = {}

            if trace_id:
                kwargs["extra"]["trace_id"] = trace_id

            return msg, kwargs

    return TraceAdapter(logger, {})
