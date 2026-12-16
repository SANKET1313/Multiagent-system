"""Execution agent: invokes providers with bounded retries and cross-provider fallback."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from app.infrastructure.tracing import TraceSpan
from app.models.schemas import (
    ChatMessage,
    CompletionRequest,
    ProviderRequest,
    ProviderResponse,
    RoutingConfigSchema,
    RoutingDecision,
)
from app.providers.provider_factory import ProviderFactory
from app.services.retry_service import RetryService


@dataclass
class AttemptRecord:
    provider: str
    model: str
    attempt_number: int
    is_fallback: bool
    response: ProviderResponse
    retries_on_target: int


@dataclass
class ExecutionOutput:
    response: ProviderResponse
    selected_provider: str
    selected_model: str
    fallback_used: bool
    fallback_count: int
    total_retries: int
    attempts: list[AttemptRecord] = field(default_factory=list)
    trace: Optional[TraceSpan] = None


class ExecutionAgent:
    """Executes completion calls across primary and fallback providers."""

    def __init__(self, provider_factory: ProviderFactory) -> None:
        self.provider_factory = provider_factory

    @staticmethod
    def build_messages(request: CompletionRequest) -> list[ChatMessage]:
        if request.messages:
            return list(request.messages)
        return [ChatMessage(role="user", content=request.prompt or "")]

    async def run(
        self,
        *,
        request_id: str,
        request: CompletionRequest,
        decision: RoutingDecision,
        routing_config: RoutingConfigSchema,
        step_order: int = 3,
    ) -> ExecutionOutput:
        rf_cfg = routing_config.retry_and_fallback
        retry_service = RetryService(
            max_retries=rf_cfg.max_retries,
            base_delay_seconds=rf_cfg.retry_base_delay_seconds,
            max_delay_seconds=rf_cfg.retry_max_delay_seconds,
        )

        span = TraceSpan(
            agent_name="execution_agent",
            step_order=step_order,
            input_summary={
                "primary_provider": decision.selected_provider,
                "primary_model": decision.selected_model,
                "max_retries": rf_cfg.max_retries,
                "max_fallbacks": rf_cfg.max_fallbacks,
            },
        )

        targets: list[tuple[str, str]] = [(decision.selected_provider, decision.selected_model)]
        for fb in decision.fallback_chain[: rf_cfg.max_fallbacks]:
            if fb not in targets:
                targets.append(fb)

        messages = self.build_messages(request)
        require_json = bool(
            request.require_json
            or request.task_type.value in routing_config.verification.require_json_for_tasks
        )

        attempts: list[AttemptRecord] = []
        total_retries = 0
        fallback_count = 0
        last_response: Optional[ProviderResponse] = None

        for idx, (provider_name, model_name) in enumerate(targets):
            is_fallback = idx > 0
            if is_fallback:
                fallback_count += 1

            provider = self.provider_factory.get(provider_name)
            provider_req = ProviderRequest(
                request_id=request_id,
                model=model_name,
                messages=messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                require_json=require_json,
                timeout_seconds=rf_cfg.timeout_seconds,
                metadata=request.metadata,
            )

            resp, target_retries = await retry_service.execute_with_retry(
                lambda p=provider, r=provider_req: p.complete(r)
            )
            total_retries += target_retries
            attempts.append(
                AttemptRecord(
                    provider=provider_name,
                    model=model_name,
                    attempt_number=idx + 1,
                    is_fallback=is_fallback,
                    response=resp,
                    retries_on_target=target_retries,
                )
            )
            last_response = resp
            if resp.success:
                span.finish(
                    status="completed",
                    output_summary={
                        "provider": provider_name,
                        "model": model_name,
                        "fallback_used": is_fallback,
                        "fallback_count": fallback_count,
                        "total_retries": total_retries,
                        "latency_ms": resp.latency_ms,
                    },
                )
                return ExecutionOutput(
                    response=resp,
                    selected_provider=provider_name,
                    selected_model=model_name,
                    fallback_used=is_fallback,
                    fallback_count=fallback_count,
                    total_retries=total_retries,
                    attempts=attempts,
                    trace=span,
                )

        assert last_response is not None
        span.finish(
            status="failed",
            output_summary={
                "attempts": len(attempts),
                "total_retries": total_retries,
                "fallback_count": fallback_count,
            },
            error_message=last_response.error_message,
        )
        return ExecutionOutput(
            response=last_response,
            selected_provider=last_response.provider,
            selected_model=last_response.model,
            fallback_used=fallback_count > 0,
            fallback_count=fallback_count,
            total_retries=total_retries,
            attempts=attempts,
            trace=span,
        )
