"""Health check API route."""

from __future__ import annotations

import platform
from datetime import datetime, timezone

from fastapi import APIRouter
from pydantic import BaseModel

from pvfic import __version__
from pvfic.config import get_settings

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    """Structured health check payload."""

    status: str
    service: str
    version: str
    verifier_version: str
    environment: str
    llm_mode: str
    python_version: str
    timestamp_utc: str


@router.get("/health", response_model=HealthResponse)
@router.get("/api/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service health and runtime metadata without exposing secrets."""
    settings = get_settings()
    return HealthResponse(
        status="ok",
        service="pvfic-backend",
        version=__version__,
        verifier_version=settings.verifier_version,
        environment=settings.env,
        llm_mode=settings.effective_llm_mode,
        python_version=platform.python_version(),
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
    )
