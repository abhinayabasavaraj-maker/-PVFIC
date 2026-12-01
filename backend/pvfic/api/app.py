"""FastAPI application factory for PVFIC."""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from pvfic import __version__
from pvfic.api.routes.health import router as health_router
from pvfic.config import get_settings


def configure_logging(level: str) -> None:
    """Configure structured root logging once."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title="Provenance-Verified Fraud Investigation Copilot (PVFIC)",
        description=(
            "Verification-first financial fraud investigation copilot: "
            "INVESTIGATE -> GENERATE STRUCTURED CLAIMS -> VERIFY CLAIMS -> GATE -> COMPILE REPORT."
        ),
        version=__version__,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health_router)
    return app


app = create_app()
