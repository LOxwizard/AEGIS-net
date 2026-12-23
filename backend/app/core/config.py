"""Application configuration loaded via pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the AEGIS-Net backend service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    aegis_env: str = "development"
    aegis_log_level: str = "INFO"

    # Local SQLite persistence (zero-server edge resilience)
    database_path: str = "./data/aegis_net.db"

    # Celery / Redis (defaults to eager local execution when Redis is unavailable)
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"
    celery_task_always_eager: bool = True

    # External telemetry feeds (optional; offline replay works without credentials)
    nasa_firms_api_key: str = ""
    noaa_user_agent: str = "aegis-net-capstone/0.1"

    # Local data, SOP corpus, vector index, and optional vision weights
    faiss_index_dir: str = "./data/faiss_index"
    sop_docs_dir: str = "./data/sops"
    samples_dir: str = "./data/samples"
    unet_weights_path: str = ""
    yolo_weights_path: str = ""

    def resolved_path(self, raw_path: str) -> Path:
        """Resolve relative paths against the backend package root."""
        path = Path(raw_path)
        if path.is_absolute():
            return path
        backend_root = Path(__file__).resolve().parents[2]
        return (backend_root / path).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
