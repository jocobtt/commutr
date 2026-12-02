"""Configuration management for Commutr application."""

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # WMATA API
    wmata_api_key: str = ""

    # Weather API
    weather_api_key: str = ""
    weather_provider: str = "openweathermap"  # or 'nws'

    # Mapping API
    maps_api_key: str = ""
    maps_provider: str = "google"  # or 'mapbox'

    # Demo mode: simulated WMATA, weather and Mapbox, so the app runs with no keys and no network.
    # Also turns off the scheduler (no texts) and the LLM health check. See src/demo/.
    demo_mode: bool = False

    # Rate limiting (per client IP). Behind a reverse proxy run uvicorn with --proxy-headers so
    # the real client address is used, or every request shares the proxy's bucket.
    rate_limit_enabled: bool = True
    rate_limit_default: str = "120/minute"  # every endpoint
    rate_limit_paid: str = "10/minute"  # endpoints that call paid or metered APIs (shared bucket)
    rate_limit_admin: str = "10/minute"  # cache, metrics and prompt admin endpoints (shared bucket)

    # Twilio SMS
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_phone_number: str = ""
    recipient_phone_number: str = ""

    # App Config
    app_env: str = "development"
    log_level: str = "INFO"
    log_format: str = "human"  # "human" or "json" (json recommended for production)
    api_port: int = 8000

    # Commute Settings
    home_address: str = ""
    work_address: str = ""

    # Arrival-based scheduling (24-hour format)
    # Instead of "leave at X time", specify when you want to ARRIVE
    desired_work_arrival_time: str = "09:00"  # When you want to arrive at work
    desired_home_arrival_time: str = "18:00"  # When you want to arrive home

    # Notification times (when to send the "time to leave" notification)
    # System will calculate: "To arrive by 9:00 AM, leave by 7:45 AM"
    morning_notification_time: str = "07:30"  # When to send AM commute notification
    evening_notification_time: str = "16:30"  # When to send PM commute notification

    timezone: str = "America/New_York"
    enable_sms_notifications: bool = False

    # Buffer time (minutes) - safety margin added to travel time
    commute_buffer_minutes: int = 5  # Add 5 min buffer for unexpected delays

    # LLM Configuration for intelligent routing
    llm_provider: str = "ollama"  # ollama, llama_cpp, or openai
    llm_model: str = "gemma4-e4b-32k"  # Model name (e.g., gemma4-e4b-32k for Ollama)
    llm_base_url: str = "http://localhost:11434"  # Ollama default URL
    llm_temperature: float = 0.3  # Lower = more deterministic routing decisions
    # Must fit the whole JSON reply: Gemma's thinking block alone can exceed 1000 tokens and a
    # truncated reply is invalid JSON.
    llm_max_tokens: int = 3000

    # Task-specific model selection — set all to the same model to disable differentiation
    llm_model_simple: str = "gemma4-e4b-32k"  # Fast: weather checks, notifications
    llm_model_standard: str = "gemma4-e4b-32k"  # Balanced: standard route optimization
    llm_model_complex: str = "gemma4-e4b-32k"  # Deep: Tree of Thoughts, self-consistency

    # Route optimization preferences
    preferred_modes: list = ["metro", "bike", "walk"]  # Ordered by preference
    avoid_modes: list = []  # Modes to avoid
    max_commute_time_minutes: int = 90  # Maximum acceptable commute time

    # Who makes the route decision. "scored": a deterministic cost model over computed routes
    # (src/routing/scoring.py), with the LLM agent as the next fallback. "llm": the agentic LLM first.
    decision_engine: str = "scored"
    # How strongly the order of preferred_modes counts, in minutes of travel per rank (0 = the
    # first-listed mode, 1 = the next, ...). Ignored once fitted weights exist
    # (scripts/fit_choice_model.py). Raise it (e.g. 10) if you want transit/biking to win unless
    # driving is much faster.
    mode_preference_minutes: float = 1.5
    # Training-aware biking, from YOUR Strava bulk export (activities.csv) and an optional plan file.
    # No Strava API calls; see src/services/training.py.
    use_training_context: bool = True
    strava_export_path: str = "data/strava/activities.csv"
    training_plan_path: str = "data/training_plan.yaml"
    choice_log_path: str = "data/choice_log.jsonl"
    choice_weights_path: str = "data/choice_weights.json"

    # Personal preferences
    walking_speed_min_per_mile: float = 14.0  # Custom walking speed: 14-17 min/mile
    # Driving is only a candidate when you actually have a car. A request can override with
    # preferences {"allow_driving": true}.
    allow_driving: bool = False
    has_personal_bike: bool = True  # Using personal bike, not bikeshare

    # Database Configuration
    database_url: str = "sqlite+aiosqlite:///./data/commutr.db"  # Async SQLite database
    database_echo: bool = False  # Set to True to log SQL queries (useful for debugging)

    # Redis Cache Configuration
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: str = ""
    cache_ttl_seconds: int = 300  # Default cache TTL (5 minutes)
    cache_llm_ttl_seconds: int = 300  # LLM response cache (5 minutes)
    cache_weather_ttl_seconds: int = 600  # Weather cache (10 minutes)
    cache_wmata_ttl_seconds: int = 60  # WMATA status cache (1 minute)
    cache_bus_ttl_seconds: int = 120  # Bus predictions/stops cache (2 minutes)

    @model_validator(mode="after")
    def _hide_personal_settings_in_demo(self) -> "Settings":
        """A demo may be shown or hosted, so it never sees the owner's data or credentials."""
        if self.demo_mode:
            for name, value in DEMO_OVERRIDES.items():
                setattr(self, name, value)
        return self


# What demo mode uses in place of anything personal, whatever .env or the environment says.
DEMO_OVERRIDES: dict[str, object] = {
    "home_address": "Vienna Metro Station",
    "work_address": "Reston Town Center",
    "recipient_phone_number": "",
    "twilio_account_sid": "",
    "twilio_auth_token": "",
    "twilio_phone_number": "",
    "enable_sms_notifications": False,
    "wmata_api_key": "",
    "weather_api_key": "",
    "maps_api_key": "",
    "use_training_context": False,
    "database_url": "sqlite+aiosqlite:///./data/demo.db",
    "choice_log_path": "data/demo_choice_log.jsonl",
    "choice_weights_path": "data/demo_choice_weights.json",
}


# Global settings instance
settings = Settings()
