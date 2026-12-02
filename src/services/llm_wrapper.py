"""LLM wrapper with observability, cost tracking, and retries using LiteLLM."""

import hashlib
import json
import logging
import time
from datetime import datetime

from litellm import acompletion
from litellm.exceptions import RateLimitError, Timeout

from src.config import settings

logger = logging.getLogger(__name__)


def _generate_cache_key(messages: list[dict], temperature: float, max_tokens: int) -> str:
    """Generate a cache key for LLM request.

    Args:
        messages: List of message dicts
        temperature: Temperature setting
        max_tokens: Max tokens setting

    Returns:
        SHA256 hash as cache key
    """
    # Create stable representation
    key_data = {
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    key_str = json.dumps(key_data, sort_keys=True)
    return hashlib.sha256(key_str.encode()).hexdigest()[:32]


class LLMCallMetrics:
    """Metrics for a single LLM call."""

    def __init__(self):
        self.request_id: str | None = None
        self.model: str | None = None
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_tokens: int = 0
        self.latency_ms: float = 0.0
        self.cost_usd: float = 0.0
        self.success: bool = False
        self.error: str | None = None
        self.timestamp: datetime = datetime.utcnow()


class LLMWrapper:
    """Wrapper for LLM calls with observability and retry logic."""

    def __init__(self):
        """Initialize LLM wrapper."""
        self.metrics_history: list[LLMCallMetrics] = []
        self.max_history = 1000  # Keep last 1000 calls

        # Configure LiteLLM
        self.model = self._get_litellm_model()
        self.max_retries = 3
        self.timeout = 30  # seconds

        logger.info(f"Initialized LLM wrapper with model: {self.model}")

    def _get_litellm_model(self) -> str:
        """Convert config to LiteLLM model string.

        Returns:
            LiteLLM model identifier (e.g., "ollama/llama3.2:3b")
        """
        if settings.llm_provider == "ollama":
            # LiteLLM format for Ollama: "ollama/<model>"
            return f"ollama/{settings.llm_model}"
        if settings.llm_provider == "openai":
            return settings.llm_model
        return f"{settings.llm_provider}/{settings.llm_model}"

    async def chat_completion(
        self,
        messages: list[dict],
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        request_id: str | None = None,
    ) -> dict:
        """Make an async LLM chat completion call with retry and tracking.

        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature (default from settings)
            max_tokens: Max tokens to generate (default from settings)
            request_id: Optional request ID for tracking (uses trace_id from context if not provided)

        Returns:
            Response dict with 'content', 'model', 'usage', etc.

        Raises:
            Exception: If all retries fail
        """
        # Get trace ID from request context if request_id not explicitly provided
        if request_id is None:
            try:
                from src.middleware.request_tracking import get_trace_id

                request_id = get_trace_id()
            except ImportError:
                pass

        metrics = LLMCallMetrics()
        metrics.request_id = request_id
        _model = model or self.model
        metrics.model = _model

        start_time = time.time()

        try:
            # Call LiteLLM with retry logic
            response = await acompletion(
                model=_model,
                messages=messages,
                temperature=temperature or settings.llm_temperature,
                max_tokens=max_tokens or settings.llm_max_tokens,
                api_base=settings.llm_base_url if settings.llm_provider == "ollama" else None,
                num_retries=self.max_retries,
                timeout=self.timeout,
            )

            # Calculate metrics
            metrics.latency_ms = (time.time() - start_time) * 1000
            metrics.success = True

            # Extract usage from response
            if hasattr(response, "usage") and response.usage:
                metrics.prompt_tokens = response.usage.prompt_tokens or 0
                metrics.completion_tokens = response.usage.completion_tokens or 0
                metrics.total_tokens = response.usage.total_tokens or 0

            # Calculate cost (LiteLLM provides this)
            if hasattr(response, "_hidden_params") and "response_cost" in response._hidden_params:
                metrics.cost_usd = response._hidden_params["response_cost"]

            # Log success
            logger.info(
                f"LLM call succeeded: {metrics.total_tokens} tokens, "
                f"{metrics.latency_ms:.0f}ms, ${metrics.cost_usd:.6f}"
            )

            # Store metrics
            self._record_metrics(metrics)

            # Extract content
            content = response.choices[0].message.content

            return {
                "content": content,
                "model": response.model,
                "usage": {
                    "prompt_tokens": metrics.prompt_tokens,
                    "completion_tokens": metrics.completion_tokens,
                    "total_tokens": metrics.total_tokens,
                },
                "cost_usd": metrics.cost_usd,
                "latency_ms": metrics.latency_ms,
            }

        except RateLimitError as e:
            metrics.error = f"Rate limit exceeded: {e}"
            metrics.latency_ms = (time.time() - start_time) * 1000
            logger.error(metrics.error)
            self._record_metrics(metrics)
            raise

        except Timeout as e:
            metrics.error = f"Request timeout after {self.timeout}s: {e}"
            metrics.latency_ms = (time.time() - start_time) * 1000
            logger.error(metrics.error)
            self._record_metrics(metrics)
            raise

        except Exception as e:
            metrics.error = f"LLM call failed: {e}"
            metrics.latency_ms = (time.time() - start_time) * 1000
            logger.error(metrics.error)
            self._record_metrics(metrics)
            raise

    async def chat_completion_cached(
        self,
        messages: list[dict],
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        request_id: str | None = None,
        use_cache: bool = True,
    ) -> dict:
        """Make an LLM call with Redis caching.

        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature (default from settings)
            max_tokens: Max tokens to generate (default from settings)
            request_id: Optional request ID for tracking
            use_cache: Whether to use caching (default: True)

        Returns:
            Response dict with 'content', 'model', 'usage', etc.
            Includes 'from_cache' boolean indicating if result was cached
        """
        temp = temperature or settings.llm_temperature
        max_tok = max_tokens or settings.llm_max_tokens

        # Generate cache key
        cache_key = f"llm:{_generate_cache_key(messages, temp, max_tok)}"

        # Try cache first
        if use_cache:
            try:
                from src.services.cache import cache_service

                cached_result = await cache_service.get(cache_key)
                if cached_result:
                    logger.info(f"LLM cache HIT: {cache_key[:16]}...")
                    cached_result["from_cache"] = True
                    return cached_result
            except Exception as e:
                logger.warning(f"Cache get failed: {e}")

        # Call LLM
        result = await self.chat_completion(
            messages=messages,
            model=model,
            temperature=temp,
            max_tokens=max_tok,
            request_id=request_id,
        )

        result["from_cache"] = False

        # Cache the result
        if use_cache:
            try:
                from src.services.cache import cache_service

                await cache_service.set(
                    cache_key,
                    result,
                    ttl=settings.cache_llm_ttl_seconds,
                )
                logger.debug(f"LLM cache SET: {cache_key[:16]}...")
            except Exception as e:
                logger.warning(f"Cache set failed: {e}")

        return result

    def _record_metrics(self, metrics: LLMCallMetrics):
        """Record metrics for analysis.

        Args:
            metrics: LLMCallMetrics object
        """
        self.metrics_history.append(metrics)

        # Trim history if needed
        if len(self.metrics_history) > self.max_history:
            self.metrics_history = self.metrics_history[-self.max_history :]

    def get_metrics_summary(self, last_n: int = 100) -> dict:
        """Get summary statistics for recent LLM calls.

        Args:
            last_n: Number of recent calls to analyze

        Returns:
            Summary statistics dict
        """
        recent = self.metrics_history[-last_n:]

        if not recent:
            return {"error": "No LLM calls recorded"}

        total = len(recent)
        successful = sum(1 for m in recent if m.success)
        failed = total - successful

        # Calculate averages for successful calls
        successful_calls = [m for m in recent if m.success]
        if successful_calls:
            avg_latency = sum(m.latency_ms for m in successful_calls) / len(successful_calls)
            avg_tokens = sum(m.total_tokens for m in successful_calls) / len(successful_calls)
            total_cost = sum(m.cost_usd for m in successful_calls)
        else:
            avg_latency = 0.0
            avg_tokens = 0.0
            total_cost = 0.0

        # Error breakdown
        errors = {}
        for m in recent:
            if m.error:
                error_type = m.error.split(":")[0]
                errors[error_type] = errors.get(error_type, 0) + 1

        return {
            "total_calls": total,
            "successful_calls": successful,
            "failed_calls": failed,
            "success_rate_pct": round((successful / total) * 100, 2) if total > 0 else 0.0,
            "avg_latency_ms": round(avg_latency, 2),
            "avg_tokens": round(avg_tokens, 2),
            "total_cost_usd": round(total_cost, 6),
            "errors": errors,
            "model": self.model,
        }

    def get_cost_breakdown(self, last_n: int = 100) -> dict:
        """Get cost breakdown by request.

        Args:
            last_n: Number of recent calls to analyze

        Returns:
            Cost breakdown dict
        """
        recent = self.metrics_history[-last_n:]

        by_request = {}
        for m in recent:
            if m.request_id and m.success:
                if m.request_id not in by_request:
                    by_request[m.request_id] = {
                        "calls": 0,
                        "tokens": 0,
                        "cost_usd": 0.0,
                    }
                by_request[m.request_id]["calls"] += 1
                by_request[m.request_id]["tokens"] += m.total_tokens
                by_request[m.request_id]["cost_usd"] += m.cost_usd

        return {
            "total_requests": len(by_request),
            "by_request": by_request,
            "total_cost_usd": sum(r["cost_usd"] for r in by_request.values()),
        }


# Global instance
llm_wrapper = LLMWrapper()
