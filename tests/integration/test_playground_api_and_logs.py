"""Integration tests for Playground API, 4-tier routing, fallbacks, timeouts, cost tracking & DB logs."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import select

from app.api.dependencies import AppContainer
from app.infrastructure.database import DatabaseManager
from app.main import create_app
from app.models.database_models import PromptExecutionLogRecord
from app.repositories.model_repository import ModelRepository
from app.services.configuration_service import AppSettings, ConfigurationService
from app.services.playground_service import PlaygroundService
from classifier.prompt_complexity_classifier import PromptComplexityClassifierEngine


def _make_completion_response(
    *,
    content: str,
    model: str,
    prompt_tokens: int = 25,
    completion_tokens: int = 45,
) -> SimpleNamespace:
    return SimpleNamespace(
        model=model.split("/", 1)[-1],
        choices=[SimpleNamespace(message=SimpleNamespace(role="assistant", content=content))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


def _build_test_app(
    tmp_path: Path,
    *,
    store_raw_prompt: bool = False,
) -> tuple[TestClient, AppContainer, DatabaseManager]:
    db_path = tmp_path / "playground_test.db"
    cfg = ConfigurationService(
        settings=AppSettings(
            DATABASE_URL=f"sqlite:///{db_path}",
            ADMIN_API_KEY="secret-admin",
            STORE_RAW_PROMPTS=store_raw_prompt,
            LOG_RAW_PROMPTS=False,
        )
    )
    db = DatabaseManager(cfg.settings.database_url)
    container = AppContainer.build(config_service=cfg, db_manager=db)
    app = create_app(container=container)
    return TestClient(app), container, db


def test_playground_api_routing_4tiers_selected_model_execution_and_analytics(tmp_path: Path) -> None:
    client, container, db = _build_test_app(tmp_path, store_raw_prompt=False)
    executed_models: list[tuple[str, str]] = []

    async def fake_completion(*, model, messages, **kwargs):
        user_msg = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        executed_models.append((model, str(user_msg)))
        return _make_completion_response(
            content=f"Handled by {model}",
            model=model,
            prompt_tokens=30,
            completion_tokens=60,
        )

    assert container.playground_service is not None
    container.playground_service.completion_fn = fake_completion

    # 1. Simple factual question -> SIMPLE -> ollama/llama3.2:3b receives prompt
    r1 = client.post("/api/playground/chat", json={"prompt": "What is the capital of Japan?"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["complexity_level"] == "SIMPLE"
    assert d1["selected_model"] == "ollama/llama3.2:3b"
    assert d1["response"] == "Handled by ollama/llama3.2:3b"
    assert d1["input_tokens"] == 30
    assert d1["output_tokens"] == 60
    assert executed_models[-1][0] == "ollama/llama3.2:3b"

    # 2. Medium coding explanation -> MEDIUM -> openai/gpt-4o-mini receives prompt
    r2 = client.post(
        "/api/playground/chat",
        json={"prompt": "Explain how Python decorators and closures work with a short code example."},
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["complexity_level"] == "MEDIUM"
    assert d2["selected_model"] == "openai/gpt-4o-mini"
    assert executed_models[-1][0] == "openai/gpt-4o-mini"

    # 3. Complex app development request -> COMPLEX -> openai/gpt-4o receives prompt
    r3 = client.post(
        "/api/playground/chat",
        json={
            "prompt": (
                "Build a production-ready FastAPI + PostgreSQL REST API microservice with JWT auth, "
                "rate limiting, Alembic migrations, Docker Compose, and pytest tests."
            )
        },
    )
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["complexity_level"] == "COMPLEX"
    assert d3["selected_model"] == "openai/gpt-4o"
    assert d3["actual_cost"] > 0.0
    assert d3["estimated_cost"] >= 0.0
    assert executed_models[-1][0] == "openai/gpt-4o"

    # 4. Advanced reasoning question -> REASONING -> anthropic/claude-3-7-sonnet-latest receives prompt
    r4 = client.post(
        "/api/playground/chat",
        json={
            "prompt": (
                "Prove by mathematical induction why greedy interval scheduling is optimal and formally "
                "derive the time and space complexity bounds step by step."
            )
        },
    )
    assert r4.status_code == 200
    d4 = r4.json()
    assert d4["complexity_level"] == "REASONING"
    assert d4["selected_model"] == "anthropic/claude-3-7-sonnet-latest"
    assert executed_models[-1][0] == "anthropic/claude-3-7-sonnet-latest"

    # 5. Classify-only endpoint analyzes WITHOUT calling generation LLM
    prev_calls = len(executed_models)
    r_cls = client.post("/api/playground/classify", json={"prompt": "What is 2 + 2?"})
    assert r_cls.status_code == 200
    assert r_cls.json()["classification"]["complexity"] == "SIMPLE"
    assert len(executed_models) == prev_calls

    # Models & routing-config endpoints
    r_mod = client.get("/api/playground/models")
    assert r_mod.status_code == 200
    assert r_mod.json()["count"] >= 6

    r_cfg = client.get("/api/playground/routing-config")
    assert r_cfg.status_code == 200
    assert set(r_cfg.json()["categories"].keys()) == {"SIMPLE", "MEDIUM", "COMPLEX", "REASONING"}

    # Privacy & DB verification in prompt_execution_logs
    with db.session_scope() as session:
        rows = list(session.execute(select(PromptExecutionLogRecord)).scalars().all())
    assert len(rows) == 4
    assert all(r.prompt is None for r in rows), "Raw prompt must not be stored when privacy store_raw_prompt=False"
    assert all(len(r.prompt_hash) == 64 for r in rows)
    assert {r.complexity_level for r in rows} == {"SIMPLE", "MEDIUM", "COMPLEX", "REASONING"}

    # Analytics endpoint aggregates accurately
    r_ana = client.get("/api/playground/analytics")
    assert r_ana.status_code == 200
    ana = r_ana.json()
    assert ana["total_classified_prompts"] == 4
    assert ana["completed_executions"] == 4
    assert ana["complexity_distribution"] == {"SIMPLE": 1, "MEDIUM": 1, "COMPLEX": 1, "REASONING": 1}
    assert ana["total_input_tokens"] == 120
    assert ana["total_output_tokens"] == 240
    assert ana["total_actual_cost_usd"] > 0.0
    assert set(ana["provider_usage"].keys()) == {"ollama", "openai", "anthropic"}


def test_playground_empty_prompt_and_classification_failure_handling(tmp_path: Path) -> None:
    client, container, db = _build_test_app(tmp_path)
    calls: list[str] = []

    async def fake_completion(*, model, messages, **kwargs):
        calls.append(model)
        return _make_completion_response(content="Safe default answer.", model=model)

    assert container.playground_service is not None
    container.playground_service.completion_fn = fake_completion

    # 5. Empty prompt rejected cleanly without invoking provider
    r_empty_chat = client.post("/api/playground/chat", json={"prompt": "   \n  "})
    r_empty_cls = client.post("/api/playground/classify", json={"prompt": ""})
    assert r_empty_chat.status_code == 400
    assert r_empty_cls.status_code == 400
    assert calls == []

    # 6. Classification failure -> graceful fallback to safe_default_model & recorded in DB
    with patch.object(
        PromptComplexityClassifierEngine,
        "classify",
        side_effect=RuntimeError("simulated classifier crash"),
    ):
        r_fail_cls = client.post("/api/playground/chat", json={"prompt": "Hello world"})
    assert r_fail_cls.status_code == 200
    body = r_fail_cls.json()
    assert body["classification_failed"] is True
    assert body["selected_model"] == "openai/gpt-4o-mini"
    assert calls == ["openai/gpt-4o-mini"]

    with db.session_scope() as session:
        rows = list(session.execute(select(PromptExecutionLogRecord)).scalars().all())
    assert len(rows) == 1
    assert rows[0].classification_failed is True
    assert rows[0].selected_model == "openai/gpt-4o-mini"


def test_playground_unavailable_model_runtime_fallback_timeout_and_db_failure_resilience(
    tmp_path: Path,
) -> None:
    client, container, db = _build_test_app(tmp_path, store_raw_prompt=True)
    assert container.playground_service is not None

    # 7. Preferred model unavailable (marked unhealthy in DB) -> routes straight to eligible fallback
    with db.session_scope() as session:
        repo = ModelRepository(session)
        ollama_row = repo.get_by_provider_and_name("ollama", "llama3.2:3b")
        assert ollama_row is not None
        ollama_row.healthy = False
        session.flush()

    seen_models_unavail: list[str] = []

    async def fake_ok(*, model, messages, **kwargs):
        seen_models_unavail.append(model)
        return _make_completion_response(content=f"OK from {model}", model=model)

    container.playground_service.completion_fn = fake_ok
    r_unavail = client.post("/api/playground/chat", json={"prompt": "What is 10 + 10?"})
    assert r_unavail.status_code == 200
    b_unavail = r_unavail.json()
    assert b_unavail["selected_model"] == "openai/gpt-4o-mini"
    assert b_unavail["fallback_used"] is True
    assert "preferred_model_unavailable" in (b_unavail["fallback_reason"] or "")
    assert seen_models_unavail == ["openai/gpt-4o-mini"]

    # 9. Runtime provider error on primary -> executes eligible fallback model and logs fallback_completed
    seen_models_fb: list[str] = []

    async def fake_primary_error_then_fallback(*, model, messages, **kwargs):
        seen_models_fb.append(model)
        if model == "openai/gpt-4o":
            raise RuntimeError("402 Insufficient credits at https://platform.openai.com/account/billing")
        return _make_completion_response(content="Recovered on Anthropic fallback!", model=model)

    container.playground_service.completion_fn = fake_primary_error_then_fallback
    r_fb = client.post(
        "/api/playground/chat",
        json={
            "prompt": (
                "Architect a distributed event-driven microservice platform in Python with FastAPI, "
                "Kafka, Postgres, retries, Docker Compose, and full pytest suite."
            )
        },
    )
    assert r_fb.status_code == 200
    b_fb = r_fb.json()
    assert b_fb["execution_status"] == "fallback_completed"
    assert b_fb["fallback_used"] is True
    assert b_fb["selected_model"] == "anthropic/claude-3-7-sonnet-latest"
    assert seen_models_fb[0] == "openai/gpt-4o"
    assert seen_models_fb[1] == "anthropic/claude-3-7-sonnet-latest"

    # 8. Provider timeout across all candidates -> HTTP 504, execution_status='failed', never claims success
    async def always_timeout(*, model, messages, **kwargs):
        raise asyncio.TimeoutError("Upstream timed out after 30s")

    container.playground_service.completion_fn = always_timeout
    r_timeout = client.post(
        "/api/playground/chat",
        json={"prompt": "Explain Python list comprehensions briefly."},
    )
    assert r_timeout.status_code == 504
    b_timeout = r_timeout.json()
    assert b_timeout["execution_status"] == "failed"
    assert "provider_timeout" in b_timeout["detail"]

    # Analytics reflects fallback & failure counts accurately
    ana = client.get("/api/playground/analytics").json()
    assert ana["total_classified_prompts"] == 3
    assert ana["fallback_count"] == 3  # unavail fallback + runtime fallback + failed all-timeout fallback attempts
    assert ana["failed_executions"] == 1

    # DB logging outage should NOT crash a completed LLM execution
    container.playground_service.completion_fn = fake_ok
    with patch.object(
        PlaygroundService,
        "_persist_execution_log",
        side_effect=None,
        return_value=("warn-id", "Database logging warning: disk read-only"),
    ):
        r_resilient = client.post("/api/playground/chat", json={"prompt": "Define entropy."})
    assert r_resilient.status_code == 200
    assert "Database logging warning" in r_resilient.json()["warnings"][0]
