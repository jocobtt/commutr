"""Tests for ModelRouter and task-appropriate model selection."""

import pytest

from src.services.model_router import (
    ModelRouter,
    TaskType,
    get_fallback_models,
    get_model_for_task,
)

# =============================================================================
# Tests: get_model_for_task
# =============================================================================


def test_get_model_for_task_simple(settings_override):
    model = get_model_for_task(TaskType.SIMPLE)
    assert model == settings_override.llm_model_simple


def test_get_model_for_task_standard(settings_override):
    model = get_model_for_task(TaskType.STANDARD)
    assert model == settings_override.llm_model_standard


def test_get_model_for_task_complex(settings_override):
    model = get_model_for_task(TaskType.COMPLEX)
    assert model == settings_override.llm_model_complex


# =============================================================================
# Tests: get_fallback_models
# =============================================================================


def test_get_fallback_models_simple_has_two():
    models = get_fallback_models(TaskType.SIMPLE)
    assert len(models) == 2


def test_get_fallback_models_standard_has_two():
    models = get_fallback_models(TaskType.STANDARD)
    assert len(models) == 2


def test_get_fallback_models_complex_has_three():
    models = get_fallback_models(TaskType.COMPLEX)
    assert len(models) == 3


def test_get_fallback_models_complex_priority_order(settings_override):
    models = get_fallback_models(TaskType.COMPLEX)
    # Preferred (complex) first, standard second, simple last
    assert models[0] == settings_override.llm_model_complex
    assert models[1] == settings_override.llm_model_standard
    assert models[2] == settings_override.llm_model_simple


def test_all_same_model_if_not_configured(monkeypatch):
    """If all three settings point to the same model, fallback chain still works."""
    from src.config import settings

    monkeypatch.setattr(settings, "llm_model_simple", "same-model:3b")
    monkeypatch.setattr(settings, "llm_model_standard", "same-model:3b")
    monkeypatch.setattr(settings, "llm_model_complex", "same-model:3b")

    models = get_fallback_models(TaskType.COMPLEX)
    assert all(m == "same-model:3b" for m in models)


# =============================================================================
# Tests: ModelRouter.call with fallback
# =============================================================================


@pytest.mark.asyncio
async def test_model_router_returns_response_and_model(monkeypatch):
    """Successful call returns (response_text, model_used) tuple."""
    router = ModelRouter()

    async def mock_call_ollama(prompt, model, temperature, max_tokens):
        return "route recommendation"

    monkeypatch.setattr(router, "_call_ollama", mock_call_ollama)

    response, model_used = await router.call(
        prompt="What is the best route?",
        task_type=TaskType.STANDARD,
    )

    assert response == "route recommendation"
    assert model_used is not None
    assert len(model_used) > 0


@pytest.mark.asyncio
async def test_model_router_falls_back_on_error(monkeypatch):
    """First model fails → second model succeeds → call_count == 2."""
    router = ModelRouter()
    call_count = 0
    called_models = []

    async def mock_call_ollama(prompt, model, temperature, max_tokens):
        nonlocal call_count
        call_count += 1
        called_models.append(model)
        if call_count == 1:
            raise ConnectionError("Model not available")
        return "fallback response"

    monkeypatch.setattr(router, "_call_ollama", mock_call_ollama)

    response, _model_used = await router.call(
        prompt="Test prompt",
        task_type=TaskType.STANDARD,
    )

    assert call_count == 2
    assert response == "fallback response"
    # First attempt should use the first fallback model, second the next in the chain
    expected_models = get_fallback_models(TaskType.STANDARD)[:2]
    assert called_models == expected_models


@pytest.mark.asyncio
async def test_model_router_raises_when_all_fail(monkeypatch):
    """RuntimeError raised when every model in the fallback chain fails."""
    router = ModelRouter()

    async def mock_call_ollama(prompt, model, temperature, max_tokens):
        raise ConnectionError("All models unavailable")

    monkeypatch.setattr(router, "_call_ollama", mock_call_ollama)

    with pytest.raises(RuntimeError, match="All models failed"):
        await router.call(prompt="Test prompt", task_type=TaskType.COMPLEX)


@pytest.mark.asyncio
async def test_model_router_uses_complex_model_first(monkeypatch):
    """Complex task_type should try the complex model before falling back."""
    from src.config import settings

    router = ModelRouter()
    first_model_tried = None

    async def mock_call_ollama(prompt, model, temperature, max_tokens):
        nonlocal first_model_tried
        if first_model_tried is None:
            first_model_tried = model
        return "ok"

    monkeypatch.setattr(router, "_call_ollama", mock_call_ollama)

    await router.call(prompt="Complex task", task_type=TaskType.COMPLEX)

    assert first_model_tried == settings.llm_model_complex


@pytest.mark.asyncio
async def test_model_router_temperature_override(monkeypatch):
    """Custom temperature is passed through to _call_ollama."""
    router = ModelRouter()
    received_temperature = None

    async def mock_call_ollama(prompt, model, temperature, max_tokens):
        nonlocal received_temperature
        received_temperature = temperature
        return "ok"

    monkeypatch.setattr(router, "_call_ollama", mock_call_ollama)

    await router.call(prompt="Test", task_type=TaskType.SIMPLE, temperature=0.1)

    assert received_temperature == 0.1


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def settings_override(monkeypatch):
    """Ensure settings have distinct model names for each tier."""
    from src.config import settings

    monkeypatch.setattr(settings, "llm_model_simple", "llama3.2:1b")
    monkeypatch.setattr(settings, "llm_model_standard", "llama3.2:3b")
    monkeypatch.setattr(settings, "llm_model_complex", "llama3.2:8b")
    return settings
