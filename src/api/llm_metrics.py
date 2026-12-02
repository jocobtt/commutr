"""API endpoints for LLM observability and metrics."""

import logging

from fastapi import APIRouter, Query

from src.services.llm_tracer import llm_tracer
from src.services.llm_wrapper import llm_wrapper
from src.services.prompt_manager import prompt_manager

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/llm", tags=["llm-metrics"])


@router.get("/metrics/summary")
async def get_llm_metrics_summary(
    last_n: int = Query(100, description="Number of recent calls to analyze", ge=1, le=1000),
):
    """Get summary statistics for LLM calls.

    Returns metrics including:
    - Total calls and success rate
    - Average latency and token usage
    - Total cost
    - Error breakdown

    Args:
        last_n: Number of recent calls to analyze (default: 100)

    Returns:
        Summary statistics dictionary
    """
    summary = llm_wrapper.get_metrics_summary(last_n=last_n)
    return summary


@router.get("/metrics/cost")
async def get_llm_cost_breakdown(
    last_n: int = Query(100, description="Number of recent calls to analyze", ge=1, le=1000),
):
    """Get cost breakdown by request.

    Useful for understanding which requests are most expensive.

    Args:
        last_n: Number of recent calls to analyze

    Returns:
        Cost breakdown dictionary
    """
    cost_data = llm_wrapper.get_cost_breakdown(last_n=last_n)
    return cost_data


@router.get("/traces/summary")
async def get_trace_summary(
    last_n: int = Query(100, description="Number of recent traces to analyze", ge=1, le=1000),
):
    """Get summary of LLM traces.

    Returns detailed trace statistics including:
    - Success/failure rates
    - Average latency and tokens
    - Breakdown by prompt name
    - Total cost

    Args:
        last_n: Number of recent traces to analyze

    Returns:
        Trace summary dictionary
    """
    summary = llm_tracer.get_trace_summary(last_n=last_n)
    return summary


@router.get("/traces")
async def get_traces(
    last_n: int = Query(20, description="Number of recent traces", ge=1, le=100),
    prompt_name: str | None = Query(None, description="Filter by prompt name"),
    request_id: str | None = Query(None, description="Filter by request ID"),
):
    """Get recent LLM traces with optional filtering.

    Args:
        last_n: Number of traces to return
        prompt_name: Filter by prompt name
        request_id: Filter by request ID

    Returns:
        List of trace dictionaries
    """
    traces = llm_tracer.get_traces(
        last_n=last_n,
        prompt_name=prompt_name,
        request_id=request_id,
    )

    return {
        "total_traces": len(traces),
        "filters": {
            "prompt_name": prompt_name,
            "request_id": request_id,
        },
        "traces": [t.to_dict() for t in traces],
    }


@router.get("/prompts")
async def get_prompts():
    """Get all loaded prompts with their metrics.

    Returns:
        Dictionary of prompt names to prompt info
    """
    prompts = prompt_manager.get_metrics_summary()
    return {
        "total_prompts": len(prompts),
        "prompts": prompts,
    }


@router.get("/prompts/{prompt_name}")
async def get_prompt_details(prompt_name: str):
    """Get details for a specific prompt.

    Args:
        prompt_name: Name of the prompt

    Returns:
        Prompt details including metrics

    Raises:
        404: If prompt not found
    """
    try:
        prompt = prompt_manager.get_prompt(prompt_name)
        return prompt.to_dict()
    except ValueError as e:
        return {"error": str(e)}, 404


@router.post("/prompts/reload")
async def reload_prompts():
    """Reload all prompts from disk.

    Useful for updating prompts without restarting the server.

    Returns:
        Confirmation with number of prompts loaded
    """
    prompt_manager.reload()
    prompts = prompt_manager.get_metrics_summary()

    return {
        "success": True,
        "prompts_loaded": len(prompts),
        "prompt_names": list(prompts.keys()),
    }


@router.post("/traces/export")
async def export_traces(
    filepath: str = "llm_traces.json",
    last_n: int | None = None,
):
    """Export LLM traces to JSON file.

    Args:
        filepath: Path to export file (default: llm_traces.json)
        last_n: Export only last N traces (default: all)

    Returns:
        Export confirmation
    """
    try:
        llm_tracer.export_traces(filepath, last_n=last_n)
        total_traces = (
            len(llm_tracer.traces) if last_n is None else min(last_n, len(llm_tracer.traces))
        )

        return {
            "success": True,
            "filepath": filepath,
            "total_traces": total_traces,
        }
    except Exception as e:
        logger.error(f"Failed to export traces: {e}")
        return {
            "success": False,
            "error": str(e),
        }


@router.get("/health")
async def get_llm_health():
    """Get LLM system health status.

    Returns health status based on:
    - Recent success rate
    - Average latency
    - Error patterns

    Returns:
        Health status dictionary
    """
    summary = llm_wrapper.get_metrics_summary(last_n=100)

    if "error" in summary:
        return {
            "status": "unknown",
            "message": "No LLM calls recorded yet",
        }

    success_rate = summary.get("success_rate_pct", 0)
    avg_latency = summary.get("avg_latency_ms", 0)

    # Determine health
    is_healthy = (
        success_rate >= 90  # At least 90% success rate
        and avg_latency < 5000  # Under 5 seconds average
    )

    status = "healthy" if is_healthy else "degraded"

    return {
        "status": status,
        "success_rate_pct": success_rate,
        "avg_latency_ms": avg_latency,
        "total_calls": summary.get("total_calls", 0),
        "model": summary.get("model", "unknown"),
        "checks": {
            "success_rate": "pass" if success_rate >= 90 else "fail",
            "latency": "pass" if avg_latency < 5000 else "fail",
        },
        "errors": summary.get("errors", {}),
    }
