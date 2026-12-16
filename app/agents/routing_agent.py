"""Routing agent: selects primary, fallback, and escalation models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from app.ai.routing_optimizer import RoutingOptimizer
from app.infrastructure.tracing import TraceSpan
from app.models.database_models import ModelRegistryRecord
from app.models.schemas import (
    CompletionRequest,
    PromptFeatures,
    RoutingConfigSchema,
    RoutingDecision,
)


@dataclass
class RoutingOutput:
    decision: RoutingDecision
    trace: TraceSpan


class RoutingAgent:
    """Selects eligible LLM models based on complexity, capability, cost, latency, and health."""

    def __init__(self, optimizer: RoutingOptimizer) -> None:
        self.optimizer = optimizer

    def run(
        self,
        *,
        models: list[ModelRegistryRecord],
        complexity: str,
        features: PromptFeatures,
        routing_config: RoutingConfigSchema,
        request: CompletionRequest,
        step_order: int = 2,
    ) -> RoutingOutput:
        span = TraceSpan(
            agent_name="routing_agent",
            step_order=step_order,
            input_summary={
                "complexity": complexity,
                "task_type": features.task_type,
                "max_budget_usd": request.max_budget_usd,
                "max_latency_ms": request.max_latency_ms,
                "preferred_provider": request.preferred_provider.value if request.preferred_provider else None,
            },
        )
        try:
            decision = self.optimizer.select_model(
                models=models,
                complexity=complexity,
                features=features,
                routing_config=routing_config,
                max_tokens=request.max_tokens,
                max_budget_usd=request.max_budget_usd,
                max_latency_ms=request.max_latency_ms,
                preferred_provider=request.preferred_provider.value if request.preferred_provider else None,
            )
            span.finish(
                status="completed",
                output_summary={
                    "selected_provider": decision.selected_provider,
                    "selected_model": decision.selected_model,
                    "routing_score": decision.routing_score,
                    "estimated_cost_usd": decision.estimated_cost_usd,
                    "fallback_model": decision.fallback_model,
                },
            )
            return RoutingOutput(decision=decision, trace=span)
        except Exception as exc:
            span.finish(status="failed", error_message=str(exc))
            raise

    def select_escalation_target(
        self,
        *,
        models: list[ModelRegistryRecord],
        features: PromptFeatures,
        routing_config: RoutingConfigSchema,
        max_tokens: int,
        current_provider: str,
        current_model: str,
        excluded: Optional[set[tuple[str, str]]] = None,
    ) -> RoutingDecision:
        current_cap = 0.5
        for m in models:
            if m.provider == current_provider and m.model_name == current_model:
                current_cap = m.capability_score
                break

        bump = routing_config.escalation.min_capability_bump
        min_cap = min(0.96, current_cap + bump)
        exclude_set = set(excluded or set())
        exclude_set.add((current_provider, current_model))

        return self.optimizer.select_model(
            models=models,
            complexity="complex",
            features=features,
            routing_config=routing_config,
            max_tokens=max_tokens,
            exclude_models=exclude_set,
            min_capability_override=min_cap,
        )
