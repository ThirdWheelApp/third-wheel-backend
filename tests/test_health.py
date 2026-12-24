"""The health check follows the same provider selection as model requests."""

import pytest
from fastapi.testclient import TestClient

from app.config.settings import settings
from app.main import app


@pytest.mark.parametrize(
    "demo, provider, anthropic, url, compat, expected",
    [
        (True, "anthropic", None, None, None, "configured"),
        (True, "openai_compatible", None, None, None, "configured"),
        (False, "anthropic", "test", None, None, "configured"),
        (False, "anthropic", None, "https://example.invalid", "test", "missing_api_key"),
        (False, "anthropic", " ", None, None, "missing_api_key"),
        (False, "openai_compatible", None, "https://example.invalid", "test", "configured"),
        (False, " OpenAI-Compatible ", None, "https://example.invalid", "test", "configured"),
        (False, "openai", "test", None, "test", "missing_api_key"),
        (False, "openai_compatible", "test", None, "test", "missing_api_key"),
        (False, "openai_compatible", "test", "https://example.invalid", None, "missing_api_key"),
        (False, "openai_compatible", "test", " ", "test", "missing_api_key"),
        (False, "openai_compatible", None, None, None, "missing_api_key"),
    ],
)
def test_health_reports_the_selected_provider(monkeypatch, demo, provider, anthropic, url, compat, expected):
    monkeypatch.setattr(settings, "DEMO_MODE", demo)
    monkeypatch.setattr(settings, "LLM_PROVIDER", provider)
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", anthropic)
    monkeypatch.setattr(settings, "OPENAI_COMPAT_BASE_URL", url)
    monkeypatch.setattr(settings, "OPENAI_COMPAT_API_KEY", compat)
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json()["llmService"] == expected
