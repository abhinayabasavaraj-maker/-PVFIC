"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_root_dir() -> Path:
    """Resolve the repository root directory from this module's location."""
    return Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Typed configuration for PVFIC backend services."""

    model_config = SettingsConfigDict(
        env_prefix="PVFIC_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "development"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    log_level: str = "INFO"

    root_dir: Path = Field(default_factory=_default_root_dir)
    data_dir: Path = Path("data")
    models_dir: Path = Path("models")
    reports_dir: Path = Path("reports")

    llm_provider: Literal["mock", "openai_compatible", "anthropic", "gemini"] = "mock"
    llm_model: str = "mock-deterministic-v1"
    llm_api_key: str = ""
    llm_base_url: str = ""

    verifier_version: str = "1.0.0"
    agent_step_budget: int = 8
    compiler_max_retries: int = 2

    def resolve_path(self, path: Path) -> Path:
        """Resolve a possibly relative path against the repository root."""
        if path.is_absolute():
            return path
        return (self.root_dir / path).resolve()

    @property
    def resolved_data_dir(self) -> Path:
        """Absolute path to the data directory."""
        return self.resolve_path(self.data_dir)

    @property
    def resolved_models_dir(self) -> Path:
        """Absolute path to the models directory."""
        return self.resolve_path(self.models_dir)

    @property
    def resolved_reports_dir(self) -> Path:
        """Absolute path to the reports directory."""
        return self.resolve_path(self.reports_dir)

    @property
    def effective_llm_mode(self) -> str:
        """Return whether live API credentials are configured or mock mode is active."""
        if self.llm_provider == "mock" or not self.llm_api_key.strip():
            return "mock"
        return self.llm_provider


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
