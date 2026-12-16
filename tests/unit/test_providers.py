"""Unit tests for OpenAI, Anthropic, and Ollama provider adapters using mocked httpx transports."""

import json

import httpx
import pytest

from app.models.schemas import ChatMessage, ProviderRequest
from app.providers.anthropic_provider import AnthropicProvider
from app.providers.ollama_provider import OllamaProvider
from app.providers.openai_provider import OpenAIProvider


def _build_request(model: str) -> ProviderRequest:
    return ProviderRequest(
        request_id="req-123",
        model=model,
        messages=[
            ChatMessage(role="system", content="Be concise."),
            ChatMessage(role="user", content="Return JSON."),
        ],
        require_json=True,
        timeout_seconds=2.0,
    )


@pytest.mark.asyncio
async def test_openai_provider_parse_and_errors() -> None:
    def ok_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "model": "gpt-4o-mini",
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
            },
        )

    client_ok = httpx.AsyncClient(transport=httpx.MockTransport(ok_handler))
    provider = OpenAIProvider(api_key="sk-test", client=client_ok)
    resp = await provider.complete(_build_request("gpt-4o-mini"))
    assert resp.success is True
    assert resp.provider == "openai"
    assert resp.content == '{"ok": true}'
    assert resp.total_tokens == 20
    assert resp.provider_request_id == "chatcmpl-1"

    # Rate limit 429
    client_429 = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(429, json={"error": "rate_limit"}))
    )
    rl_resp = await OpenAIProvider(api_key="sk-test", client=client_429).complete(_build_request("gpt-4o-mini"))
    assert rl_resp.success is False
    assert rl_resp.is_rate_limit is True
    assert rl_resp.retryable is True
    assert rl_resp.error_code == "rate_limit"

    # Timeout
    def timeout_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    client_to = httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler))
    to_resp = await OpenAIProvider(api_key="sk-test", client=client_to).complete(_build_request("gpt-4o-mini"))
    assert to_resp.success is False
    assert to_resp.is_timeout is True
    assert to_resp.retryable is True
    assert to_resp.error_code == "provider_timeout"


@pytest.mark.asyncio
async def test_anthropic_provider_parse_and_errors() -> None:
    def ok_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        assert "system" in body
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "model": "claude-3-5-haiku-latest",
                "content": [{"type": "text", "text": '{"status": "ready"}'}],
                "usage": {"input_tokens": 18, "output_tokens": 9},
            },
        )

    client_ok = httpx.AsyncClient(transport=httpx.MockTransport(ok_handler))
    provider = AnthropicProvider(api_key="sk-ant-test", client=client_ok)
    resp = await provider.complete(_build_request("claude-3-5-haiku-latest"))
    assert resp.success is True
    assert resp.provider == "anthropic"
    assert resp.input_tokens == 18
    assert resp.output_tokens == 9
    assert resp.total_tokens == 27

    # Missing key does not raise
    missing = await AnthropicProvider(api_key="your-anthropic-api-key-here").complete(
        _build_request("claude-3-5-haiku-latest")
    )
    assert missing.success is False
    assert missing.error_code == "missing_api_key"
    assert missing.retryable is False


@pytest.mark.asyncio
async def test_ollama_provider_parse_and_health() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "llama3.2:3b"}]})
        return httpx.Response(
            200,
            json={
                "model": "llama3.2:3b",
                "created_at": "2026-12-14T00:00:00Z",
                "message": {"role": "assistant", "content": '{"answer": 42}'},
                "prompt_eval_count": 10,
                "eval_count": 6,
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OllamaProvider(client=client)
    health = await provider.health_check()
    assert health["healthy"] is True

    resp = await provider.complete(_build_request("llama3.2:3b"))
    assert resp.success is True
    assert resp.provider == "ollama"
    assert resp.total_tokens == 16
    assert provider.estimate_cost(100, 50, 0.0, 0.0) == 0.0
