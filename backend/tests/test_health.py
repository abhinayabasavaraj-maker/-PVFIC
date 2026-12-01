"""Phase 1 tests for PVFIC configuration and health endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from pvfic.api.app import create_app
from pvfic.config import Settings


def test_health_endpoints() -> None:
    """Both /health and /api/health should return 200 with safe metadata."""
    app = create_app()
    client = TestClient(app)

    for path in ("/health", "/api/health"):
        resp = client.get(path)
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["service"] == "pvfic-backend"
        assert body["llm_mode"] == "mock"
        assert "verifier_version" in body
        assert "api_key" not in body


def test_settings_never_treats_empty_key_as_live() -> None:
    """Missing API key should automatically fall back to mock LLM mode."""
    cfg = Settings(llm_provider="openai_compatible", llm_api_key="")
    assert cfg.effective_llm_mode == "mock"

    cfg_live = Settings(llm_provider="openai_compatible", llm_api_key="test-key-value")
    assert cfg_live.effective_llm_mode == "openai_compatible"
