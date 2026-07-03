"""
Centralised configuration — reads from environment / .env file.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from pydantic import field_validator
try:
    from pydantic_settings import BaseSettings
except ImportError:
    from pydantic import BaseSettings  # type: ignore[no-redef]

# Load .env if present
load_dotenv(Path(__file__).parent.parent / ".env")


class Settings(BaseSettings):
    # ── IBM watsonx.ai ──────────────────────────────────────────────────────
    watsonx_api_key: str = ""
    watsonx_project_id: str = ""
    watsonx_url: str = "https://eu-de.ml.cloud.ibm.com"

    granite_llm_model: str = "ibm/granite-4-h-small"
    granite_embedding_model: str = "ibm/slate-125m-english-rtrvr"
    granite_vision_model: str = "ibm/granite-vision-3-2-2b"

    # ── Langflow ─────────────────────────────────────────────────────────────
    langflow_api_url: str = "http://localhost:7860"
    langflow_api_key: str = ""

    # ── IBM Orchestrate ──────────────────────────────────────────────────────
    orchestrate_api_url: str = "https://api.ibm.com/orchestrate/v1"
    orchestrate_api_key: str = ""

    # ── Redis ────────────────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"

    # ── App ──────────────────────────────────────────────────────────────────
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    debug: bool = False
    log_level: str = "INFO"

    # ── Price alerts ─────────────────────────────────────────────────────────
    alert_check_interval_minutes: int = 30
    max_price_history_days: int = 90

    # ── Supported e-commerce scrapers (mock keys) ────────────────────────────
    enabled_sources: List[str] = ["amazon", "walmart", "bestbuy", "target", "ebay"]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False

    @field_validator("watsonx_url", mode="before")
    @classmethod
    def fix_watsonx_url(cls, v: str) -> str:
        """Strip accidental leading colon that can appear in .env files."""
        return v.lstrip(":")

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if v.upper() not in allowed:
            raise ValueError(f"log_level must be one of {allowed}")
        return v.upper()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


# Convenience alias
settings = get_settings()
