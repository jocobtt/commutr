"""Task-appropriate model selection with automatic fallback chain.

Different tasks require different levels of reasoning capability:
- SIMPLE tasks (weather checks, notifications) → small, fast model
- STANDARD tasks (route optimization, reflection) → balanced model
- COMPLEX tasks (Tree of Thoughts, self-consistency) → large, capable model

If the preferred model is unavailable, the router automatically falls back to
the next model in the chain without raising an error to the caller.
"""

import logging
from enum import Enum

import httpx

from src.config import settings

logger = logging.getLogger(__name__)


class TaskType(str, Enum):
    """Classification of LLM task complexity."""

    SIMPLE = "simple"  # Weather checks, notification text generation
    STANDARD = "standard"  # Route optimization, reflection, planning steps
    COMPLEX = "complex"  # Tree of Thoughts, self-consistency sampling


# Ordered fallback chains per task type.
# Values are settings attribute names — resolved at call time so config overrides work.
_FALLBACK_CHAINS: dict[TaskType, list[str]] = {
    TaskType.SIMPLE: ["llm_model_simple", "llm_model_standard"],
    TaskType.STANDARD: ["llm_model_standard", "llm_model_simple"],
    TaskType.COMPLEX: ["llm_model_complex", "llm_model_standard", "llm_model_simple"],
}


def get_model_for_task(task_type: TaskType) -> str:
    """Return the preferred model name for the given task type.

    Args:
        task_type: Classification of the task

    Returns:
        Model name string from settings (e.g., "llama3.2:3b")
    """
    attr = _FALLBACK_CHAINS[task_type][0]
    return getattr(settings, attr)


def get_fallback_models(task_type: TaskType) -> list[str]:
    """Return all model names to try for a task type, in priority order.

    Args:
        task_type: Classification of the task

    Returns:
        List of model names from settings, preferred first
    """
    return [getattr(settings, attr) for attr in _FALLBACK_CHAINS[task_type]]


class ModelRouter:
    """Routes LLM calls to the appropriate model with automatic fallback.

    Usage:
        result, model_used = await model_router.call(
            prompt="...",
            task_type=TaskType.COMPLEX,
        )
    """

    async def call(
        self,
        prompt: str,
        task_type: TaskType = TaskType.STANDARD,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> tuple[str, str]:
        """Call Ollama with automatic model selection and fallback.

        Tries models in the fallback chain for the given task type.
        Returns on the first successful call.

        Args:
            prompt: The prompt string to send
            task_type: Task complexity classification
            temperature: Override for LLM temperature (uses settings default if None)
            max_tokens: Override for max tokens (uses settings default if None)

        Returns:
            (response_text, model_used) tuple

        Raises:
            RuntimeError: If all models in the fallback chain fail
        """
        _temperature = temperature if temperature is not None else settings.llm_temperature
        _max_tokens = max_tokens if max_tokens is not None else settings.llm_max_tokens
        models = get_fallback_models(task_type)
        last_error: Exception | None = None

        for model in models:
            try:
                response = await self._call_ollama(
                    prompt=prompt,
                    model=model,
                    temperature=_temperature,
                    max_tokens=_max_tokens,
                )
                logger.debug(f"ModelRouter: used {model} for {task_type} task")
                return response, model
            except Exception as e:
                logger.warning(
                    f"ModelRouter: {model} failed for {task_type} task: {e}. "
                    f"Trying next fallback..."
                )
                last_error = e

        raise RuntimeError(f"All models failed for task_type={task_type}: {last_error}")

    async def _call_ollama(
        self,
        prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Single Ollama /api/generate call with the specified model.

        Args:
            prompt: Raw prompt string
            model: Ollama model name (e.g., "llama3.2:3b")
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            Response text string

        Raises:
            httpx.HTTPError: On HTTP error
            KeyError: If response structure is unexpected
        """
        url = f"{settings.llm_base_url}/api/generate"
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                url,
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                    },
                    "format": "json",
                },
            )
            response.raise_for_status()
            return response.json()["response"]


# Module-level singleton — import and use directly
model_router = ModelRouter()
