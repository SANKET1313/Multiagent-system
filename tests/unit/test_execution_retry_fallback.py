"""Unit tests for retry backoff and cross-provider fallback behavior."""

import pytest

from app.agents.execution_agent import ExecutionAgent
from app.models.schemas import (
    CompletionRequest,
    ProviderRequest,
    ProviderResponse,
    RoutingDecision,
)
from app.providers.provider_factory import ProviderFactory
from app.services.configuration_service import ConfigurationService
from app.services.retry_service import RetryService
from tests.fixtures.mock_providers import MockLLMProvider


@pytest.mark.asyncio
async def test_retry_service_retries_transient_errors_then_succeeds() -> None:
    delays: list[float] = []

    async def fake_sleep(sec: float) -> None:
        delays.append(sec)

    calls = 0

    async def flaky_op() -> ProviderResponse:
        nonlocal calls
        calls += 1
        if calls < 3:
            return ProviderResponse(
                provider="openai",
                model="gpt-4o-mini",
                raw_status="429",
                success=False,
                error_code="rate_limit",
                error_message="429",
                retryable=True,
                is_rate_limit=True,
            )
        return ProviderResponse(
            provider="openai",
            model="gpt-4o-mini",
            content="Recovered!",
            success=True,
        )

    service = RetryService(max_retries=2, base_delay_seconds=0.1, max_delay_seconds=1.0, sleep_fn=fake_sleep)
    resp, retries = await service.execute_with_retry(flaky_op)
    assert resp.success is True
    assert retries == 2
    assert len(delays) == 2
    assert delays[1] >= delays[0]


@pytest.mark.asyncio
async def test_execution_agent_cross_provider_fallback_and_total_failure() -> None:
    cfg_svc = ConfigurationService(
        routing_config_path="config/routing.yaml",
        models_config_path="config/models.yaml",
    )
    cfg_svc.routing_config.retry_and_fallback.max_retries = 1
    cfg_svc.routing_config.retry_and_fallback.max_fallbacks = 2
    cfg_svc.routing_config.retry_and_fallback.retry_base_delay_seconds = 0.0

    # Primary (openai) always returns 429; Fallback (anthropic) succeeds
    def always_fail(req: ProviderRequest, call_num: int) -> ProviderResponse:
        return ProviderResponse(
            provider="openai",
            model=req.model,
            raw_status="429",
            success=False,
            error_code="rate_limit",
            error_message="Rate limited",
            retryable=True,
            is_rate_limit=True,
        )

    openai_mock = MockLLMProvider("openai", handler=always_fail)
    anthropic_mock = MockLLMProvider("anthropic", default_content="Anthropic fallback succeeded.")
    ollama_mock = MockLLMProvider("ollama")

    factory = ProviderFactory(
        cfg_svc,
        overrides={"openai": openai_mock, "anthropic": anthropic_mock, "ollama": ollama_mock},
    )
    agent = ExecutionAgent(factory)

    decision = RoutingDecision(
        selected_provider="openai",
        selected_model="gpt-4o-mini",
        estimated_cost_usd=0.0001,
        expected_latency_ms=900.0,
        routing_score=0.85,
        selection_reason="test primary",
        fallback_provider="anthropic",
        fallback_model="claude-3-5-haiku-latest",
        fallback_chain=[("anthropic", "claude-3-5-haiku-latest"), ("ollama", "llama3.2:3b")],
    )

    outcome = await agent.run(
        request_id="req-fb-1",
        request=CompletionRequest(prompt="Say hello"),
        decision=decision,
        routing_config=cfg_svc.routing_config,
    )
    assert outcome.response.success is True
    assert outcome.selected_provider == "anthropic"
    assert outcome.fallback_used is True
    assert outcome.fallback_count == 1
    assert outcome.total_retries == 1
    assert len(openai_mock.calls) == 2

    # Now fail all providers
    anthropic_mock.handler = lambda req, n: ProviderResponse(
        provider="anthropic",
        model=req.model,
        raw_status="500",
        success=False,
        error_code="provider_server_error",
        error_message="500 down",
        retryable=False,
    )
    ollama_mock.handler = lambda req, n: ProviderResponse(
        provider="ollama",
        model=req.model,
        raw_status="timeout",
        success=False,
        error_code="provider_timeout",
        error_message="timed out",
        retryable=False,
        is_timeout=True,
    )

    failed_outcome = await agent.run(
        request_id="req-fb-2",
        request=CompletionRequest(prompt="Say hello"),
        decision=decision,
        routing_config=cfg_svc.routing_config,
    )
    assert failed_outcome.response.success is False
    assert failed_outcome.fallback_count == 2
    assert len(failed_outcome.attempts) == 3
