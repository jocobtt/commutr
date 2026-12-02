"""LLM tracing decorator for detailed observability."""

import functools
import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class LLMTrace:
    """Detailed trace of a single LLM interaction."""

    # Identifiers
    trace_id: str
    request_id: str | None
    timestamp: datetime

    # Prompt details
    prompt_name: str | None
    prompt_version: str | None
    system_prompt: str | None
    user_prompt: str
    messages: list[dict]

    # Model config
    model: str
    temperature: float
    max_tokens: int

    # Response
    response_content: str | None
    response_raw: dict | None

    # Metrics
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float

    # Status
    success: bool
    error: str | None

    # Quality (optional, added later)
    quality_score: float | None = None
    validation_errors: list[str] | None = None

    def to_dict(self) -> dict:
        """Convert to dict for JSON serialization."""
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d

    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=2)


class LLMTracer:
    """Tracer for LLM calls with storage and analysis."""

    def __init__(self, max_traces: int = 1000):
        """Initialize tracer.

        Args:
            max_traces: Maximum number of traces to keep in memory
        """
        self.traces: list[LLMTrace] = []
        self.max_traces = max_traces

    def record_trace(self, trace: LLMTrace):
        """Record an LLM trace.

        Args:
            trace: LLMTrace object
        """
        self.traces.append(trace)

        # Trim if needed
        if len(self.traces) > self.max_traces:
            self.traces = self.traces[-self.max_traces :]

        # Log trace summary
        if trace.success:
            logger.info(
                f"LLM trace: {trace.trace_id} | "
                f"{trace.prompt_name or 'unknown'} | "
                f"{trace.latency_ms:.0f}ms | "
                f"{trace.total_tokens} tokens | "
                f"${trace.cost_usd:.6f}"
            )
        else:
            logger.error(
                f"LLM trace FAILED: {trace.trace_id} | "
                f"{trace.prompt_name or 'unknown'} | "
                f"Error: {trace.error}"
            )

    def get_traces(
        self,
        last_n: int | None = None,
        prompt_name: str | None = None,
        request_id: str | None = None,
    ) -> list[LLMTrace]:
        """Get traces with optional filtering.

        Args:
            last_n: Return only last N traces
            prompt_name: Filter by prompt name
            request_id: Filter by request ID

        Returns:
            List of LLMTrace objects
        """
        traces = self.traces

        if prompt_name:
            traces = [t for t in traces if t.prompt_name == prompt_name]

        if request_id:
            traces = [t for t in traces if t.request_id == request_id]

        if last_n:
            traces = traces[-last_n:]

        return traces

    def get_trace_summary(self, last_n: int = 100) -> dict:
        """Get summary statistics for traces.

        Args:
            last_n: Number of recent traces to analyze

        Returns:
            Summary dict
        """
        recent = self.traces[-last_n:]

        if not recent:
            return {"error": "No traces recorded"}

        total = len(recent)
        successful = sum(1 for t in recent if t.success)
        failed = total - successful

        # Averages for successful traces
        successful_traces = [t for t in recent if t.success]
        if successful_traces:
            avg_latency = sum(t.latency_ms for t in successful_traces) / len(successful_traces)
            avg_tokens = sum(t.total_tokens for t in successful_traces) / len(successful_traces)
            total_cost = sum(t.cost_usd for t in successful_traces)
        else:
            avg_latency = 0.0
            avg_tokens = 0.0
            total_cost = 0.0

        # By prompt name
        by_prompt = {}
        for t in recent:
            if t.prompt_name:
                if t.prompt_name not in by_prompt:
                    by_prompt[t.prompt_name] = {"count": 0, "success": 0, "fail": 0}
                by_prompt[t.prompt_name]["count"] += 1
                if t.success:
                    by_prompt[t.prompt_name]["success"] += 1
                else:
                    by_prompt[t.prompt_name]["fail"] += 1

        return {
            "total_traces": total,
            "successful": successful,
            "failed": failed,
            "success_rate_pct": round((successful / total) * 100, 2) if total > 0 else 0.0,
            "avg_latency_ms": round(avg_latency, 2),
            "avg_tokens": round(avg_tokens, 2),
            "total_cost_usd": round(total_cost, 6),
            "by_prompt": by_prompt,
        }

    def export_traces(self, filepath: str, last_n: int | None = None):
        """Export traces to JSON file.

        Args:
            filepath: Path to save JSON file
            last_n: Export only last N traces (default: all)
        """
        traces = self.traces[-last_n:] if last_n else self.traces
        data = [t.to_dict() for t in traces]

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

        logger.info(f"Exported {len(traces)} traces to {filepath}")


def trace_llm_call(
    prompt_name: str | None = None,
    request_id_func: Callable | None = None,
):
    """Decorator to trace LLM calls with detailed logging.

    Args:
        prompt_name: Name of prompt being used
        request_id_func: Function to extract request_id from args/kwargs

    Example:
        @trace_llm_call(prompt_name="route_optimization")
        async def optimize_route(self, origin, destination):
            response = await llm_wrapper.chat_completion(messages=[...])
            return response
    """

    def decorator(func: Callable):
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            # Generate trace ID
            trace_id = f"trace-{int(time.time() * 1000)}"

            # Extract request ID if function provided
            request_id = None
            if request_id_func:
                try:
                    request_id = request_id_func(*args, **kwargs)
                except Exception as e:
                    logger.warning(f"Failed to extract request_id: {e}")

            # Create trace object (will be populated by function)
            trace = LLMTrace(
                trace_id=trace_id,
                request_id=request_id,
                timestamp=datetime.utcnow(),
                prompt_name=prompt_name,
                prompt_version=None,
                system_prompt=None,
                user_prompt="",
                messages=[],
                model="",
                temperature=0.0,
                max_tokens=0,
                response_content=None,
                response_raw=None,
                latency_ms=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                cost_usd=0.0,
                success=False,
                error=None,
            )

            start_time = time.time()

            try:
                # Call function
                result = await func(*args, **kwargs)

                # Update trace with success
                trace.latency_ms = (time.time() - start_time) * 1000
                trace.success = True

                # Try to extract trace details from result if it's a dict
                if isinstance(result, dict):
                    trace.response_content = result.get("content", "")
                    trace.response_raw = result
                    if "usage" in result:
                        usage = result["usage"]
                        trace.prompt_tokens = usage.get("prompt_tokens", 0)
                        trace.completion_tokens = usage.get("completion_tokens", 0)
                        trace.total_tokens = usage.get("total_tokens", 0)
                    trace.cost_usd = result.get("cost_usd", 0.0)
                    trace.model = result.get("model", "")

                # Record trace
                llm_tracer.record_trace(trace)

                return result

            except Exception as e:
                # Update trace with error
                trace.latency_ms = (time.time() - start_time) * 1000
                trace.error = str(e)
                llm_tracer.record_trace(trace)
                raise

        return async_wrapper

    return decorator


# Global instance
llm_tracer = LLMTracer()
