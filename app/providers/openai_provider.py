"""OpenAI provider adapter using httpx with full error normalization."""

from __future__ import annotations

import time
from typing import Any, Optional

import httpx

from app.models.schemas import ProviderRequest, ProviderResponse
from app.providers.base import BaseProvider


class OpenAIProvider(BaseProvider):
    provider_name = "openai"

    def __init__(
        self,
        *,
        api_key: Optional[str],
        base_url: str = "https://api.openai.com/v1",
        client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.api_key = api_key.strip() if api_key else None
        self.base_url = base_url.rstrip("/")
        self._injected_client = client

    def _has_valid_key(self) -> bool:
        return bool(self.api_key and not self.api_key.startswith("your-"))

    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        start = time.perf_counter()
        if not self._has_valid_key():
            return self.error_response(
                model=request.model,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                raw_status="missing_credentials",
                error_code="missing_api_key",
                error_message="OPENAI_API_KEY is not configured.",
                retryable=False,
            )

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.require_json:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            if self._injected_client is not None:
                resp = await self._injected_client.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=request.timeout_seconds,
                )
            else:
                async with httpx.AsyncClient(timeout=request.timeout_seconds) as client:
                    resp = await client.post(
                        f"{self.base_url}/chat/completions",
                        json=payload,
                        headers=headers,
                    )
        except httpx.TimeoutException as exc:
            return self.error_response(
                model=request.model,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                raw_status="timeout",
                error_code="provider_timeout",
                error_message=f"OpenAI request timed out: {exc}",
                retryable=True,
                is_timeout=True,
            )
        except httpx.HTTPError as exc:
            return self.error_response(
                model=request.model,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                raw_status="connection_error",
                error_code="provider_connection_error",
                error_message=f"OpenAI connection error: {exc}",
                retryable=True,
            )

        latency_ms = (time.perf_counter() - start) * 1000.0
        if resp.status_code == 429:
            return self.error_response(
                model=request.model,
                latency_ms=latency_ms,
                raw_status="429",
                error_code="rate_limit",
                error_message="OpenAI rate limit exceeded.",
                retryable=True,
                is_rate_limit=True,
            )
        if resp.status_code >= 500:
            return self.error_response(
                model=request.model,
                latency_ms=latency_ms,
                raw_status=str(resp.status_code),
                error_code="provider_server_error",
                error_message=f"OpenAI server error ({resp.status_code}).",
                retryable=True,
            )
        if resp.status_code >= 400:
            return self.error_response(
                model=request.model,
                latency_ms=latency_ms,
                raw_status=str(resp.status_code),
                error_code="provider_client_error",
                error_message=f"OpenAI rejected request ({resp.status_code}): {resp.text[:300]}",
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
        choices = raw_payload.get("choices") or []
        content = ""
        if choices:
            message = choices[0].get("message") or {}
            content = message.get("content") or ""
        usage = raw_payload.get("usage") or {}
        input_tokens = int(usage.get("prompt_tokens", 0))
        output_tokens = int(usage.get("completion_tokens", 0))
        total_tokens = int(usage.get("total_tokens", input_tokens + output_tokens))
        return ProviderResponse(
            provider=self.provider_name,
            model=raw_payload.get("model", model),
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            latency_ms=round(latency_ms, 3),
            provider_request_id=raw_payload.get("id"),
            raw_status="200",
            success=True,
        )

    async def health_check(self) -> dict[str, Any]:
        if not self._has_valid_key():
            return {"healthy": False, "configured": False, "reason": "OPENAI_API_KEY not set"}
        try:
            headers = {"Authorization": f"Bearer {self.api_key}"}
            if self._injected_client is not None:
                resp = await self._injected_client.get(f"{self.base_url}/models", headers=headers, timeout=5.0)
            else:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    resp = await client.get(f"{self.base_url}/models", headers=headers)
            healthy = resp.status_code == 200
            return {
                "healthy": healthy,
                "configured": True,
                "status_code": resp.status_code,
                "reason": "ok" if healthy else f"HTTP {resp.status_code}",
            }
        except Exception as exc:
            return {"healthy": False, "configured": True, "reason": str(exc)}
