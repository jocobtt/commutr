"""API routes for web dashboard."""

import logging

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from src.config import settings

logger = logging.getLogger(__name__)

router = APIRouter()
templates = Jinja2Templates(directory="templates")


@router.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    """
    Render the main dashboard page.

    The dashboard provides:
    - Real-time route recommendations
    - Live transit status updates via Server-Sent Events
    - Weather information
    - Service disruption alerts
    - Interactive route visualization
    """
    logger.info("Rendering dashboard")

    return templates.TemplateResponse(
        "dashboard.html",
        {
            "request": request,
            "title": "Commutr - DC Transit Optimizer",
            "home_address": settings.home_address or "Not configured",
            "work_address": settings.work_address or "Not configured",
        },
    )
