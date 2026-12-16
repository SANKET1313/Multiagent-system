"""Deterministic mock LLM providers for unit, integration, and API tests."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Optional

from app.models.schemas import ProviderRequest, ProviderResponse
from app.providers.base import BaseProvider


class MockLLMProvider(BaseProvider):
    """Configurable mock provider supporting queued outcomes, latency, and health checks."""

    def __init__(
        self,
        provider_name: str,
        *,
        healthy: bool = True,
        default_content: str = "Mock response content for verification.",
        input_tokens: int = 40,
        output_tokens: int = 60,
        latency_ms: float = 120.0,
        handler: Optional[Callable[[ProviderRequest, int], ProviderResponse]] = None,
    ) -> None:
        self.provider_name = provider_name
        self.healthy = healthy
        self.default_content = default_content
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.latency_ms = latency_ms
        self.handler = handler
        self.calls: list[ProviderRequest] = []
        self.queued_responses: dict[str, list[ProviderResponse]] = defaultdict(list)

    def queue_response(self, model: str, response: ProviderResponse) -> None:
        self.queued_responses[model].append(response)

    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        self.calls.append(request)
        call_num = len(self.calls)

        if self.queued_responses[request.model]:
            return self.queued_responses[request.model].pop(0)

        if self.handler is not None:
            return self.handler(request, call_num)

        return ProviderResponse(
            provider=self.provider_name,
            model=request.model,
            content=self.default_content,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            total_tokens=self.input_tokens + self.output_tokens,
            latency_ms=self.latency_ms,
            provider_request_id=f"mock-{self.provider_name}-{call_num}",
            raw_status="200",
            success=True,
        )

    async def health_check(self) -> dict[str, Any]:
        return {
            "healthy": self.healthy,
            "configured": True,
            "reason": "ok" if self.healthy else "mock_unhealthy",
        }

    def normalize_response(
        self,
        raw_payload: dict[str, Any],
        *,
        model: str,
        latency_ms: float,
    ) -> ProviderResponse:
        return ProviderResponse(
            provider=self.provider_name,
            model=model,
            content=str(raw_payload.get("content", "")),
            input_tokens=int(raw_payload.get("input_tokens", 0)),
            output_tokens=int(raw_payload.get("output_tokens", 0)),
            total_tokens=int(raw_payload.get("total_tokens", 0)),
            latency_ms=latency_ms,
            provider_request_id=raw_payload.get("id"),
            raw_status="200",
            success=True,
        )
