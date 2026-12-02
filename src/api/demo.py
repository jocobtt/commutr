"""Demo-mode controls. Only registered when DEMO_MODE=true."""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from src.demo import state

router = APIRouter(prefix="/api/v1/demo", tags=["demo"])


class Scenario(BaseModel):
    """The simulated world. Omitted fields keep their current value."""

    weather: Literal["clear", "rain", "snow", "storm", "cold", "windy"] | None = None
    alerts: bool | None = None


def _current() -> dict:
    return {"weather": state.weather, "alerts": state.alerts}


@router.get("/scenario")
async def get_scenario() -> dict:
    """The simulated weather and whether a rail incident is active."""
    return _current()


@router.post("/scenario")
async def set_scenario(body: Scenario) -> dict:
    """Change the simulated weather and/or incident, then ask for a route again."""
    if body.weather is not None:
        state.weather = body.weather
    if body.alerts is not None:
        state.alerts = body.alerts
    return _current()
