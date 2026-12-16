"""Integration tests for LiteLLM `/v1/chat/completions`, fallback recovery, privacy, and SQLite logs."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
from litellm import Router
import pytest
from sqlalchemy import select

from app.api.dependencies import AppContainer
from app.infrastructure.database import DatabaseManager
from app.main import create_app
from app.models.database_models import RequestRecord
from app.services.configuration_service import AppSettings, ConfigurationService


def _make_litellm_response(
    *,
    content: str,
    model_name: str,
    provider: str,
    prompt_tokens: int = 20,
    completion_tokens: int = 40,
    attempted_fallbacks: int = 0,
    response_cost: float = 0.0,
) -> SimpleNamespace:
    return SimpleNamespace(
        model=model_name.split("/", 1)[-1],
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(role="assistant", content=content),
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
        _hidden_params={
            "custom_llm_provider": provider,
            "litellm_model_name": model_name,
            "response_cost": response_cost,
            "additional_headers": {
                "x-litellm-attempted-fallbacks": attempted_fallbacks,
                "x-litellm-attempted-retries": 0,
            },
        },
    )


def test_chat_completions_routing_headers_fallback_privacy_and_sqlite(
    tmp_path: Path,
    monkeypatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("LOG_PROMPTS", "false")
    caplog.set_level(logging.INFO, logger="autopilot.gateway")
    db_path = tmp_path / "gateway.db"
    settings = AppSettings(
        DATABASE_URL=f"sqlite:///{db_path}",
        ADMIN_API_KEY="test-admin",
        STORE_RAW_PROMPTS=False,
        LOG_RAW_PROMPTS=False,
    )
    cfg = ConfigurationService(settings=settings)
    db = DatabaseManager(settings.database_url)
    container = AppContainer.build(config_service=cfg, db_manager=db)
    app = create_app(container=container)
    client = TestClient(app)

    assert container.tier_router is not None

    # 1. Trivial prompt -> simple tier -> ollama/llama3.2:3b
    async def mock_simple(*, model, messages, **kwargs):
        assert model == "tier-simple"
        return _make_litellm_response(
            content="Paris.",
            model_name="ollama/llama3.2:3b",
            provider="ollama",
            prompt_tokens=10,
            completion_tokens=5,
        )

    container.tier_router.router.acompletion = AsyncMock(side_effect=mock_simple)  # type: ignore[method-assign]
    resp1 = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "What is the capital of France?"}]},
    )
    assert resp1.status_code == 200
    assert resp1.headers["x-complexity-tier"] == "simple"
    assert resp1.headers["x-routed-model"] == "ollama/llama3.2:3b"
    assert resp1.headers["x-fallback-used"] == "false"
    body1 = resp1.json()
    assert body1["choices"][0]["message"]["content"] == "Paris."
    assert body1["routing"]["baseline_cost_usd"] > body1["routing"]["cost_usd"]

    # 2. Complex prompt + primary failure -> fallback fires -> openai/gpt-4o recorded in SQLite
    async def mock_failover(*, model, messages, **kwargs):
        if model == "tier-complex":
            raise RuntimeError("Anthropic upstream 503 unavailable")
        return _make_litellm_response(
            content="Distributed consensus analysis from GPT-4o fallback.",
            model_name="openai/gpt-4o",
            provider="openai",
            prompt_tokens=80,
            completion_tokens=120,
            attempted_fallbacks=0,
        )

    container.tier_router.router.acompletion = AsyncMock(side_effect=mock_failover)  # type: ignore[method-assign]
    secret_prompt = (
        "Design a fault-tolerant distributed consensus engine step-by-step. "
        "Derive mathematical invariants, compare Raft vs Paxos, and return JSON schema."
    )
    resp2 = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": secret_prompt}]},
    )
    assert resp2.status_code == 200
    assert resp2.headers["x-complexity-tier"] == "complex"
    assert resp2.headers["x-routed-model"] == "openai/gpt-4o"
    assert resp2.headers["x-fallback-used"] == "true"

    # 3. Per-request overrides: x-force-model and max_cost_tier
    async def mock_override(*, model, messages, **kwargs):
        return _make_litellm_response(
            content="Forced model reply.",
            model_name=model,
            provider="openai",
            prompt_tokens=12,
            completion_tokens=15,
        )

    container.tier_router.router.acompletion = AsyncMock(side_effect=mock_override)  # type: ignore[method-assign]
    resp_force = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
        headers={"x-force-model": "openai/gpt-4o-mini"},
    )
    assert resp_force.status_code == 200
    assert resp_force.headers["x-routed-model"] == "openai/gpt-4o-mini"

    resp_cap = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "max_cost_tier": "simple",
            "messages": [{"role": "user", "content": secret_prompt}],
        },
    )
    assert resp_cap.status_code == 200
    assert resp_cap.headers["x-complexity-tier"] == "simple"

    # 4. Verify SQLite request-log rows contain all required metrics and respect LOG_PROMPTS=false
    with db.session_scope() as session:
        rows = list(session.execute(select(RequestRecord)).scalars().all())
        assert len(rows) == 4
        for rec in rows:
            assert rec.raw_prompt is None
            assert len(rec.prompt_hash) == 64
            assert rec.prompt_length > 0
            assert rec.tier in {"simple", "medium", "complex"}
            assert rec.complexity_score is not None
            assert rec.confidence is not None
            assert rec.routed_model is not None
            assert rec.prompt_tokens > 0
            assert rec.completion_tokens > 0
            assert rec.baseline_cost_usd >= rec.cost_usd
            assert rec.latency_ms >= 0.0

        fb_rows = [r for r in rows if r.fallback_used]
        assert len(fb_rows) == 1
        assert fb_rows[0].routed_model == "openai/gpt-4o"

    # 5. Verify Complexity & Routing metrics endpoint aggregates SQLite accurately
    cr_metrics = client.get("/api/v1/metrics/complexity-routing")
    assert cr_metrics.status_code == 200
    cr_data = cr_metrics.json()
    assert cr_data["total_requests"] == 4
    assert cr_data["fallback_count"] == 1
    assert cr_data["cost_saved_usd"] > 0.0
    assert len(cr_data["confidence_histogram"]) == 10

    # 6. Verify /v1/routing/preview works without calling external providers
    prev = client.post(
        "/v1/routing/preview",
        json={"prompt": "What is 10 + 5?"},
    )
    assert prev.status_code == 200
    assert prev.json()["tier"] == "simple"

    # 7. Verify LOG_PROMPTS=false never leaked raw prompt text in structured logs
    assert "Raft vs Paxos" not in caplog.text


@pytest.mark.asyncio
async def test_native_litellm_router_fallback_chain() -> None:
    from router.config import load_litellm_routing_config
    from router.litellm_router import TierRouter

    cfg = load_litellm_routing_config("config/routing.yaml")
    native_router = Router(
        model_list=[
            {
                "model_name": "tier-simple",
                "litellm_params": {
                    "model": "ollama/llama3.2:3b",
                    "mock_response": RuntimeError("ollama timeout"),
                },
            },
            {
                "model_name": "openai/gpt-4o-mini",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "mock_response": "Recovered by fallback deployment.",
                },
            },
        ],
        fallbacks=[{"tier-simple": ["openai/gpt-4o-mini"]}],
        num_retries=0,
        set_verbose=False,
    )
    tier_router = TierRouter(config=cfg, router_instance=native_router)
    res = await tier_router.acompletion(
        messages=[{"role": "user", "content": "What is 2 + 2?"}],
    )
    assert res.decision.tier == "simple"
    assert res.routed_model == "openai/gpt-4o-mini"
    assert res.fallback_used is True
    assert res.content == "Recovered by fallback deployment."


def test_sqlite_migration_adds_new_columns_safely(tmp_path: Path) -> None:
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(legacy_db)
    conn.execute(
        """
        CREATE TABLE requests (
            id VARCHAR(64) PRIMARY KEY,
            correlation_id VARCHAR(64) NOT NULL,
            created_at DATETIME,
            updated_at DATETIME,
            prompt_hash VARCHAR(128) NOT NULL,
            raw_prompt TEXT,
            task_type VARCHAR(32),
            complexity VARCHAR(32),
            complexity_confidence FLOAT,
            classifier_used VARCHAR(64),
            classifier_fallback_used BOOLEAN,
            classifier_fallback_reason TEXT,
            selected_provider VARCHAR(32),
            selected_model VARCHAR(128),
            fallback_used BOOLEAN,
            fallback_count INTEGER,
            retry_count INTEGER,
            input_tokens INTEGER,
            output_tokens INTEGER,
            total_tokens INTEGER,
            estimated_cost_usd FLOAT,
            actual_cost_usd FLOAT,
            baseline_highest_tier_cost_usd FLOAT,
            latency_ms FLOAT,
            status VARCHAR(32),
            error_code VARCHAR(64),
            error_message TEXT,
            response_content TEXT,
            verification_status VARCHAR(32),
            escalated BOOLEAN,
            escalation_count INTEGER,
            escalation_model VARCHAR(128)
        )
        """
    )
    conn.commit()
    conn.close()

    db = DatabaseManager(f"sqlite:///{legacy_db}")
    db.create_tables()

    conn2 = sqlite3.connect(legacy_db)
    cols = {row[1] for row in conn2.execute("PRAGMA table_info(requests)").fetchall()}
    conn2.close()

    required_cols = {
        "tier",
        "complexity_score",
        "confidence",
        "routed_model",
        "fallback_used",
        "prompt_tokens",
        "completion_tokens",
        "cost_usd",
        "baseline_cost_usd",
        "latency_ms",
    }
    assert required_cols.issubset(cols)
