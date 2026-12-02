"""Demo mode: run the whole decision pipeline with no API keys and no network.

``DEMO_MODE=true`` replaces the three external services (WMATA, the weather provider, and Mapbox)
with offline stand-ins, at the lowest level that still exercises our own logic:

* WMATA: ``WMATAClient._request`` serves fixtures, so incident parsing, line status and
  trip-relevance all run for real.
* Weather: the raw ``get_current_weather`` / ``get_forecast`` calls are faked, so the commute
  analysis (bike impact, penalties) runs for real.
* Mapping: geocoding resolves WMATA stations from the bundled snapshot plus a few landmarks, and
  directions are great-circle estimates per travel mode.

Everything downstream is the production code: candidates, safety constraints, the cost model,
the explanation. Switch the weather and alerts at runtime with ``POST /api/v1/demo/scenario``.
Times from the mapping stand-in are estimates, not a routing engine, and say so in the response.
"""

from src.demo.world import install, state

__all__ = ["install", "state"]
