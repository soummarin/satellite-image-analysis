"""Settings, read from the environment or .env."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TERRASCOPE_API_", env_file=".env", extra="ignore")

    max_upload_mb: int = 200
    max_pixels: int = 4096 * 4096
    device: str = "auto"
    cached_models: int = 3
    dropout_passes: int = 12
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:4173"]
    log_level: str = "INFO"


@lru_cache
def settings() -> Settings:
    return Settings()
