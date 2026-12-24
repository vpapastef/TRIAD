"""Centralised configuration using pydantic-settings.

Configuration is loaded from:
1. Environment variables (highest priority)
2. .env file (if present)
3. Default values

Usage:
    from triad.config import settings

    api_key = settings.gemini_api_key
    seeds = settings.default_seeds
"""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # API Keys
    gemini_api_key: str = Field(default="", validation_alias="GEMINI_API_KEY")
    google_api_key: str = Field(default="", validation_alias="GOOGLE_API_KEY")
    google_api_keys: str = Field(default="", validation_alias="GOOGLE_API_KEYS")
    groq_api_keys: str = Field(default="", validation_alias="GROQ_API_KEYS")

    # Run defaults
    default_seeds: list[int] = Field(default=[42, 123, 456, 512, 789])
    default_timeout: int = Field(default=36000)
    output_dir: str = Field(default="results")

    # Concept-generation defaults
    default_gemini_model: str = Field(default="gemini-2.5-flash")
    gemini_request_delay: float = Field(default=5.0)


settings = Settings()
