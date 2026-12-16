"""Shared pytest fixtures for isolated DB, config, and mocked providers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from fastapi.testclient import TestClient
import pytest

from app.api.dependencies import AppContainer
from app.infrastructure.database import DatabaseManager
from app.main import create_app
from app.services.configuration_service import AppSettings, ConfigurationService
from tests.fixtures.mock_providers import MockLLMProvider


@pytest.fixture()
def temp_db_url(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'test_autopilot.db'}"


@pytest.fixture()
def test_settings(tmp_path: Path, temp_db_url: str, monkeypatch: pytest.MonkeyPatch) -> AppSettings:
    monkeypatch.setenv("ADMIN_API_KEY", "test-admin-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    return AppSettings(
        ADMIN_API_KEY="test-admin-secret",
        DATABASE_URL=temp_db_url,
        ROUTING_CONFIG_PATH="config/routing.yaml",
        MODELS_CONFIG_PATH="config/models.yaml",
        CLASSIFIER_MODEL_PATH=str(tmp_path / "missing_model.joblib"),
        CLASSIFIER_METADATA_PATH=str(tmp_path / "missing_metadata.json"),
        VERIFICATION_ASYNC=False,
    )


@pytest.fixture()
def mock_providers() -> dict[str, MockLLMProvider]:
    return {
        "openai": MockLLMProvider(
            "openai",
            default_content='{"company": "Acme", "total": 100, "status": "ok"}',
            input_tokens=30,
            output_tokens=45,
            latency_ms=110.0,
        ),
        "anthropic": MockLLMProvider(
            "anthropic",
            default_content="def solve():\n    return 'Verified solution with detailed reasoning steps.'",
            input_tokens=50,
            output_tokens=80,
            latency_ms=140.0,
        ),
        "ollama": MockLLMProvider(
            "ollama",
            default_content="Paris is the capital of France, located on the Seine River.",
            input_tokens=15,
            output_tokens=20,
            latency_ms=80.0,
        ),
    }


@pytest.fixture()
def test_container(
    tmp_path: Path,
    test_settings: AppSettings,
    mock_providers: dict[str, MockLLMProvider],
) -> AppContainer:
    # Copy routing.yaml into tmp_path so tests mutating config never modify repo config
    routing_copy = tmp_path / "routing.yaml"
    routing_copy.write_text(Path("config/routing.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    cfg = ConfigurationService(
        settings=test_settings,
        routing_config_path=str(routing_copy),
        models_config_path="config/models.yaml",
    )
    # Speed up retry delays in tests
    cfg.routing_config.retry_and_fallback.retry_base_delay_seconds = 0.0
    cfg.routing_config.retry_and_fallback.retry_max_delay_seconds = 0.0

    db = DatabaseManager(test_settings.database_url)
    return AppContainer.build(
        config_service=cfg,
        db_manager=db,
        provider_overrides=mock_providers,
    )


@pytest.fixture()
def api_client(test_container: AppContainer) -> Iterator[TestClient]:
    app = create_app(container=test_container)
    with TestClient(app) as client:
        yield client
