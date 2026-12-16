"""Base provider interface and normalized error helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from app.models.schemas import ProviderRequest, ProviderResponse
from app.services.cost_calculator import CostCalculator


class BaseProvider(ABC):
    """Common interface implemented by OpenAI, Anthropic, and Ollama adapters."""

    provider_name: str = "base"

    @abstractmethod
    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        """Execute a completion call and return a normalized ProviderResponse."""

    @abstractmethod
    async def health_check(self) -> dict[str, Any]:
        """Check provider availability without raising unhandled exceptions."""

    def estimate_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        input_cost_per_1k: float,
        output_cost_per_1k: float,
    ) -> float:
        """Estimate USD cost for token usage given configured per-1k rates."""
        return CostCalculator.compute_cost(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            input_cost_per_1k=input_cost_per_1k,
            output_cost_per_1k=output_cost_per_1k,
        )

    @abstractmethod
    def normalize_response(
        self,
        raw_payload: dict[str, Any],
        *,
        model: str,
        latency_ms: float,
    ) -> ProviderResponse:
        """Normalize raw provider response JSON into ProviderResponse."""

    def error_response(
        self,
        *,
        model: str,
        latency_ms: float,
        raw_status: str,
        error_code: str,
        error_message: str,
        retryable: bool = False,
        is_rate_limit: bool = False,
        is_timeout: bool = False,
    ) -> ProviderResponse:
        return ProviderResponse(
            provider=self.provider_name,
            model=model,
            content="",
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
            latency_ms=round(latency_ms, 3),
            provider_request_id=None,
            raw_status=raw_status,
            success=False,
            error_code=error_code,
            error_message=error_message,
            retryable=retryable,
            is_rate_limit=is_rate_limit,
            is_timeout=is_timeout,
        )
