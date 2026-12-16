"""Observability agent: structured logging, traces, and provider health checks."""

from __future__ import annotations

import logging
from typing import Any

from app.infrastructure.logging import get_logger, log_event
from app.providers.provider_factory import ProviderFactory
from app.services.model_registry import ModelRegistryService

logger = get_logger(__name__)


class ObservabilityAgent:
    """Monitors provider health and logs operational telemetry safely without secrets."""

    def __init__(self, provider_factory: ProviderFactory) -> None:
        self.provider_factory = provider_factory

    async def check_all_providers(
        self, registry_service: ModelRegistryService | None = None
    ) -> dict[str, dict[str, Any]]:
        statuses: dict[str, dict[str, Any]] = {}
        for name, provider in self.provider_factory.all_providers().items():
            status = await provider.health_check()
            statuses[name] = status
            if registry_service is not None:
                # Keep locally reachable or mocked providers healthy; mark unreachable providers unhealthy
                # only when explicitly checked in operational refresh.
                registry_service.set_provider_health(name, bool(status.get("healthy", False)))
        log_event(logger, logging.INFO, "provider_health_checked", providers=statuses)
        return statuses

    @staticmethod
    def log_request_completed(
        *,
        request_id: str,
        provider: str,
        model: str,
        complexity: str,
        latency_ms: float,
        total_tokens: int,
        actual_cost_usd: float,
        fallback_used: bool,
    ) -> None:
        log_event(
            logger,
            logging.INFO,
            "completion_executed",
            request_id=request_id,
            provider=provider,
            model=model,
            complexity=complexity,
            latency_ms=latency_ms,
            total_tokens=total_tokens,
            actual_cost_usd=actual_cost_usd,
            fallback_used=fallback_used,
        )

    @staticmethod
    def log_provider_attempt(
        *,
        request_id: str,
        provider: str,
        model: str,
        attempt_number: int,
        is_fallback: bool,
        success: bool,
        retries_on_target: int,
        latency_ms: float,
        error_code: str | None = None,
    ) -> None:
        log_event(
            logger,
            logging.INFO if success else logging.WARNING,
            "provider_attempt",
            request_id=request_id,
            provider=provider,
            model=model,
            attempt_number=attempt_number,
            is_fallback=is_fallback,
            success=success,
            retries_on_target=retries_on_target,
            latency_ms=latency_ms,
            error_code=error_code,
        )

    @staticmethod
    def log_verification_event(
        *,
        request_id: str,
        passed: bool,
        quality_score: float,
        escalation_recommended: bool,
        duration_ms: float,
    ) -> None:
        log_event(
            logger,
            logging.INFO if passed else logging.WARNING,
            "verification_evaluated",
            request_id=request_id,
            passed=passed,
            quality_score=quality_score,
            escalation_recommended=escalation_recommended,
            duration_ms=duration_ms,
        )

    @staticmethod
    def log_escalation_event(
        *,
        request_id: str,
        from_model: str,
        to_model: str,
        reason: str | None,
    ) -> None:
        log_event(
            logger,
            logging.WARNING,
            "escalation_triggered",
            request_id=request_id,
            from_model=from_model,
            to_model=to_model,
            reason=reason,
        )

    @staticmethod
    def log_request_failed(
        *,
        request_id: str,
        error_code: str,
        error_message: str,
    ) -> None:
        log_event(
            logger,
            logging.ERROR,
            "completion_failed",
            request_id=request_id,
            error_code=error_code,
            error_message=error_message,
        )
