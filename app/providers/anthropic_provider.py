"""Anthropic provider adapter using httpx with full error normalization."""

from __future__ import annotations

import time
from typing import Any, Optional

import httpx

from app.models.schemas import ProviderRequest, ProviderResponse
from app.providers.base import BaseProvider


class AnthropicProvider(BaseProvider):
    provider_name = "anthropic"
    anthropic_version = "2023-06-01"

    def __init__(
        self,
        *,
        api_key: Optional[str],
        base_url: str = "https://api.anthropic.com",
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
                error_message="ANTHROPIC_API_KEY is not configured.",
                retryable=False,
            )

        system_parts: list[str] = []
        messages: list[dict[str, str]] = []
        for msg in request.messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            else:
                role = msg.role if msg.role in {"user", "assistant"} else "user"
                messages.append({"role": role, "content": msg.content})

        if not messages:
            messages = [{"role": "user", "content": "\n".join(system_parts)}]
            system_parts = []

        if request.require_json:
            system_parts.append("Respond strictly with valid JSON only.")

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        if system_parts:
            payload["system"] = "\n".join(system_parts)

        headers = {
            "x-api-key": self.api_key or "",
            "anthropic-version": self.anthropic_version,
            "Content-Type": "application/json",
        }

        try:
            if self._injected_client is not None:
                resp = await self._injected_client.post(
                    f"{self.base_url}/v1/messages",
                    json=payload,
                    headers=headers,
                    timeout=request.timeout_seconds,
                )
            else:
                async with httpx.AsyncClient(timeout=request.timeout_seconds) as client:
                    resp = await client.post(
                        f"{self.base_url}/v1/messages",
                        json=payload,
                        headers=headers,
                    )
        except httpx.TimeoutException as exc:
            return self.error_response(
                model=request.model,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                raw_status="timeout",
                error_code="provider_timeout",
                error_message=f"Anthropic request timed out: {exc}",
                retryable=True,
                is_timeout=True,
            )
        except httpx.HTTPError as exc:
            return self.error_response(
                model=request.model,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                raw_status="connection_error",
                error_code="provider_connection_error",
                error_message=f"Anthropic connection error: {exc}",
                retryable=True,
            )

        latency_ms = (time.perf_counter() - start) * 1000.0
        if resp.status_code == 429:
            return self.error_response(
                model=request.model,
                latency_ms=latency_ms,
                raw_status="429",
                error_code="rate_limit",
                error_message="Anthropic rate limit exceeded.",
                retryable=True,
                is_rate_limit=True,
            )
        if resp.status_code >= 500 or resp.status_code == 529:
            return self.error_response(
                model=request.model,
                latency_ms=latency_ms,
                raw_status=str(resp.status_code),
                error_code="provider_server_error",
                error_message=f"Anthropic server error ({resp.status_code}).",
                retryable=True,
            )
        if resp.status_code >= 400:
            return self.error_response(
                model=request.model,
                latency_ms=latency_ms,
                raw_status=str(resp.status_code),
                error_code="provider_client_error",
                error_message=f"Anthropic rejected request ({resp.status_code}): {resp.text[:300]}",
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
        blocks = raw_payload.get("content") or []
        texts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
        content = "\n".join(t for t in texts if t)
        usage = raw_payload.get("usage") or {}
        input_tokens = int(usage.get("input_tokens", 0))
        output_tokens = int(usage.get("output_tokens", 0))
        return ProviderResponse(
            provider=self.provider_name,
            model=raw_payload.get("model", model),
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            latency_ms=round(latency_ms, 3),
            provider_request_id=raw_payload.get("id"),
            raw_status="200",
            success=True,
        )

    async def health_check(self) -> dict[str, Any]:
        if not self._has_valid_key():
            return {"healthy": False, "configured": False, "reason": "ANTHROPIC_API_KEY not set"}
        try:
            headers = {
                "x-api-key": self.api_key or "",
                "anthropic-version": self.anthropic_version,
            }
            if self._injected_client is not None:
                resp = await self._injected_client.get(f"{self.base_url}/v1/models", headers=headers, timeout=5.0)
            else:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    resp = await client.get(f"{self.base_url}/v1/models", headers=headers)
            healthy = resp.status_code == 200
            return {
                "healthy": healthy,
                "configured": True,
                "status_code": resp.status_code,
                "reason": "ok" if healthy else f"HTTP {resp.status_code}",
            }
        except Exception as exc:
            return {"healthy": False, "configured": True, "reason": str(exc)}
