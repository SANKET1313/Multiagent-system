"""Ollama local provider adapter using httpx."""

from __future__ import annotations

import time
from typing import Any, Optional

import httpx

from app.models.schemas import ProviderRequest, ProviderResponse
from app.providers.base import BaseProvider


class OllamaProvider(BaseProvider):
    provider_name = "ollama"

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._injected_client = client

    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        start = time.perf_counter()
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [m.model_dump() for m in request.messages],
            "stream": False,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens,
            },
        }
        if request.require_json:
            payload["format"] = "json"

        try:
            if self._injected_client is not None:
                resp = await self._injected_client.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                    timeout=request.timeout_seconds,
                )
            else:
                async with httpx.AsyncClient(timeout=request.timeout_seconds) as client:
                    resp = await client.post(f"{self.base_url}/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            return self.error_response(
                model=request.model,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                raw_status="timeout",
                error_code="provider_timeout",
                error_message=f"Ollama request timed out: {exc}",
                retryable=True,
                is_timeout=True,
            )
        except httpx.HTTPError as exc:
            return self.error_response(
                model=request.model,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                raw_status="connection_error",
                error_code="provider_connection_error",
                error_message=f"Ollama connection error: {exc}",
                retryable=True,
            )

        latency_ms = (time.perf_counter() - start) * 1000.0
        if resp.status_code == 429:
            return self.error_response(
                model=request.model,
                latency_ms=latency_ms,
                raw_status="429",
                error_code="rate_limit",
                error_message="Ollama rate limit exceeded.",
                retryable=True,
                is_rate_limit=True,
            )
        if resp.status_code >= 500:
            return self.error_response(
                model=request.model,
                latency_ms=latency_ms,
                raw_status=str(resp.status_code),
                error_code="provider_server_error",
                error_message=f"Ollama server error ({resp.status_code}).",
                retryable=True,
            )
        if resp.status_code >= 400:
            return self.error_response(
                model=request.model,
                latency_ms=latency_ms,
                raw_status=str(resp.status_code),
                error_code="provider_client_error",
                error_message=f"Ollama rejected request ({resp.status_code}): {resp.text[:300]}",
                retryable=False,
            )

        return self.normalize_response(resp.json(), model=request.model, latency_ms=latency_ms)

    def normalize_response(
        self,
        raw_payload: dict[str, Any],
        *,
        model: str,
        latency_ms: float,
    ) -> ProviderResponse:
        message = raw_payload.get("message") or {}
        content = message.get("content") or raw_payload.get("response") or ""
        input_tokens = int(raw_payload.get("prompt_eval_count", 0))
        output_tokens = int(raw_payload.get("eval_count", 0))
        return ProviderResponse(
            provider=self.provider_name,
            model=raw_payload.get("model", model),
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            latency_ms=round(latency_ms, 3),
            provider_request_id=raw_payload.get("created_at"),
            raw_status="200",
            success=True,
        )

    async def health_check(self) -> dict[str, Any]:
        try:
            if self._injected_client is not None:
                resp = await self._injected_client.get(f"{self.base_url}/api/tags", timeout=3.0)
            else:
                async with httpx.AsyncClient(timeout=3.0) as client:
                    resp = await client.get(f"{self.base_url}/api/tags")
            healthy = resp.status_code == 200
            return {
                "healthy": healthy,
                "configured": True,
                "status_code": resp.status_code,
                "reason": "ok" if healthy else f"HTTP {resp.status_code}",
            }
        except Exception as exc:
            return {"healthy": False, "configured": True, "reason": str(exc)}
