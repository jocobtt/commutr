"""LLM service for intelligent route optimization and decision-making."""

import json
import logging
from typing import Any

import httpx

from src.config import settings

logger = logging.getLogger(__name__)


class LLMService:
    """Service for interacting with local or remote LLMs for route optimization."""

    def __init__(self):
        self.provider = settings.llm_provider
        self.model = settings.llm_model
        self.base_url = settings.llm_base_url
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.llm_max_tokens

    async def analyze_route_options(
        self,
        origin: str,
        destination: str,
        route_options: list[dict[str, Any]],
        weather_data: dict[str, Any] | None = None,
        current_time: str | None = None,
        disruptions: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Use LLM to analyze multiple route options and recommend the best one.

        The LLM considers:
        - Travel time and reliability
        - Weather conditions (rain, cold, heat)
        - Current disruptions
        - Time of day
        - User preferences
        - Physical effort vs. time trade-offs

        Args:
            origin: Starting location
            destination: Ending location
            route_options: List of possible routes with details
            weather_data: Current weather conditions
            current_time: Current time for context
            disruptions: List of current transit disruptions

        Returns:
            Dict with recommended route and reasoning
        """
        logger.info(f"Analyzing {len(route_options)} route options with LLM")

        # Build context for the LLM
        context = self._build_route_context(
            origin=origin,
            destination=destination,
            route_options=route_options,
            weather_data=weather_data,
            current_time=current_time,
            disruptions=disruptions,
        )

        # Get LLM recommendation
        response = await self._call_llm(context)

        return response

    async def recommend_departure_time(
        self,
        origin: str,
        destination: str,
        desired_arrival_time: str,
        historical_data: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Use LLM to recommend optimal departure time based on arrival goal.

        Considers:
        - Desired arrival time
        - Historical commute patterns
        - Current day/time context
        - Buffer time for delays
        - Weather forecast

        Args:
            origin: Starting location
            destination: Ending location
            desired_arrival_time: When you need to arrive
            historical_data: Past commute data for pattern recognition

        Returns:
            Dict with recommended departure time and reasoning
        """
        logger.info(f"Computing optimal departure time for arrival at {desired_arrival_time}")

        prompt = f"""You are a transit routing expert for the Washington DC metro area.

Task: Recommend when to leave {origin} to arrive at {destination} by {desired_arrival_time}.

Consider:
- Typical commute patterns for this route
- Time of day and day of week
- Need for buffer time (delays, waiting for connections)
- Weather conditions

Provide a recommendation in this JSON format:
{{
    "recommended_departure_time": "HH:MM",
    "buffer_minutes": <number>,
    "reasoning": "<brief explanation>",
    "confidence": "<high|medium|low>"
}}
"""

        response = await self._call_llm(prompt)
        return response

    def _build_route_context(
        self,
        origin: str,
        destination: str,
        route_options: list[dict[str, Any]],
        weather_data: dict[str, Any] | None,
        current_time: str | None,
        disruptions: list[dict[str, Any]] | None,
    ) -> str:
        """Build the context/prompt for route analysis."""

        prompt = f"""You are a transit routing expert for the Washington DC metro area, specializing in commutes from South Arlington to Reston.

Task: Analyze the following route options and recommend the BEST one for the current conditions.

Origin: {origin}
Destination: {destination}
Current Time: {current_time or "Not specified"}

User Preferences:
- Preferred modes: {", ".join(settings.preferred_modes)}
- Avoid modes: {", ".join(settings.avoid_modes) if settings.avoid_modes else "None"}
- Max commute time: {settings.max_commute_time_minutes} minutes

"""

        # Add weather context
        if weather_data:
            prompt += f"\nWeather Conditions:\n{json.dumps(weather_data, indent=2)}\n"

        # Add disruptions
        if disruptions and len(disruptions) > 0:
            prompt += f"\nCurrent Disruptions:\n{json.dumps(disruptions, indent=2)}\n"

        # Add route options
        prompt += f"\nRoute Options ({len(route_options)} total):\n"
        for i, route in enumerate(route_options, 1):
            prompt += f"\nOption {i}:\n{json.dumps(route, indent=2)}\n"

        # Add instruction for response format
        prompt += """
Based on all factors above, recommend the BEST route option. Consider:
1. Total travel time
2. Weather impact (e.g., avoid biking in rain)
3. Reliability (metro delays, traffic)
4. Physical comfort vs. time trade-offs
5. User preferences

Respond in this JSON format:
{
    "recommended_option": <1-based index>,
    "reasoning": "<detailed explanation of why this is best>",
    "concerns": ["<any concerns or caveats>"],
    "alternative": <1-based index of second-best option>,
    "confidence": "<high|medium|low>"
}
"""

        return prompt

    async def _call_llm(self, prompt: str) -> dict[str, Any]:
        """
        Call the configured LLM provider.

        Supports:
        - Ollama (local)
        - OpenAI (remote)
        - llama.cpp (local)
        """
        if self.provider == "ollama":
            return await self._call_ollama(prompt)
        if self.provider == "openai":
            return await self._call_openai(prompt)
        raise ValueError(f"Unsupported LLM provider: {self.provider}")

    async def _call_ollama(self, prompt: str) -> dict[str, Any]:
        """Call Ollama API for local LLM inference."""
        url = f"{self.base_url}/api/generate"

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
            "format": "json",  # Request JSON response
        }

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()

                data = response.json()
                llm_response = data.get("response", "{}")

                # Parse JSON response
                try:
                    result = json.loads(llm_response)
                    logger.info(
                        f"LLM analysis complete: {result.get('reasoning', 'No reasoning provided')[:100]}"
                    )
                    return result
                except json.JSONDecodeError:
                    logger.warning(f"LLM returned non-JSON response: {llm_response[:200]}")
                    return {
                        "error": "Failed to parse LLM response",
                        "raw_response": llm_response,
                    }

        except httpx.RequestError as e:
            logger.error(f"Error calling Ollama: {e}")
            return {
                "error": f"LLM service unavailable: {e!s}",
                "fallback": "Using heuristic route selection",
            }

    async def _call_openai(self, prompt: str) -> dict[str, Any]:
        """Call OpenAI API via LiteLLM."""
        import litellm

        try:
            response = await litellm.acompletion(
                model=f"openai/{self.model}",
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            content = response.choices[0].message.content or ""
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                return {"recommendation": content, "raw_response": content}

        except litellm.exceptions.AuthenticationError as e:
            logger.error(f"OpenAI authentication failed (check OPENAI_API_KEY): {e}")
            return {"error": f"OpenAI authentication failed: {e!s}"}
        except litellm.exceptions.RateLimitError as e:
            logger.warning(f"OpenAI rate limit hit: {e}")
            return {"error": f"OpenAI rate limit: {e!s}"}
        except Exception as e:
            logger.error(f"OpenAI API call failed: {e}")
            return {"error": f"OpenAI service unavailable: {e!s}"}

    async def health_check(self) -> bool:
        """Check if the LLM service is available and responding."""
        if self.provider == "ollama":
            try:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    response = await client.get(f"{self.base_url}/api/tags")
                    return response.status_code == 200
            except (httpx.HTTPError, OSError) as e:
                logger.warning(f"LLM health check failed: {e}")
                return False
        if self.provider == "openai":
            import os

            return bool(os.getenv("OPENAI_API_KEY"))
        return False


# Global LLM service instance
llm_service = LLMService()
