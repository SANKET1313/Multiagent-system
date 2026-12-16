"""Configuration-driven multi-criteria LLM routing optimizer."""

from __future__ import annotations

from typing import Optional

from app.models.database_models import ModelRegistryRecord
from app.models.schemas import (
    CandidateModelScore,
    PromptFeatures,
    RoutingConfigSchema,
    RoutingDecision,
)
from app.services.cost_calculator import CostCalculator


class NoEligibleModelError(RuntimeError):
    """Raised when no model satisfies capability, health, budget, and latency constraints."""

    def __init__(
        self,
        message: str,
        *,
        budget_filtered_count: int = 0,
        latency_filtered_count: int = 0,
        candidates: Optional[list[CandidateModelScore]] = None,
    ) -> None:
        super().__init__(message)
        self.budget_filtered_count = budget_filtered_count
        self.latency_filtered_count = latency_filtered_count
        self.candidates = candidates or []


class RoutingOptimizer:
    """Selects the optimal model and fallback chain using configurable weights and constraints.

    TODO: Incorporate sliding-window P95 latency, distributed circuit breakers, and
    real-time provider rate-limit budget tracking into scoring.
    """

    def select_model(
        self,
        *,
        models: list[ModelRegistryRecord],
        complexity: str,
        features: PromptFeatures,
        routing_config: RoutingConfigSchema,
        max_tokens: int,
        max_budget_usd: Optional[float] = None,
        max_latency_ms: Optional[float] = None,
        preferred_provider: Optional[str] = None,
        exclude_models: Optional[set[tuple[str, str]]] = None,
        min_capability_override: Optional[float] = None,
    ) -> RoutingDecision:
        excluded = exclude_models or set()
        tier_cfg = routing_config.complexity_tiers[complexity]
        task_req = routing_config.task_requirements.get(
            features.task_type,
            routing_config.task_requirements.get("general"),
        )

        budget_cap = (
            max_budget_usd
            if max_budget_usd is not None
            else routing_config.constraints.default_max_budget_usd
        )
        latency_cap = (
            max_latency_ms
            if max_latency_ms is not None
            else routing_config.constraints.default_max_latency_ms
        )

        min_capability = tier_cfg.min_capability
        if task_req is not None:
            min_capability = max(min_capability, task_req.min_capability)
        if min_capability_override is not None:
            min_capability = max(min_capability, min_capability_override)

        need_json = bool(features.requires_json or (task_req and task_req.require_json))
        need_reasoning = bool(
            (task_req and task_req.require_reasoning) or features.reasoning_indicator_count >= 2
        )

        expected_output_tokens = min(max_tokens, tier_cfg.default_expected_output_tokens)
        total_estimated_tokens = features.estimated_token_count + expected_output_tokens

        preliminary: list[tuple[ModelRegistryRecord, float]] = []
        rejected_candidates: list[CandidateModelScore] = []
        budget_filtered_count = 0
        latency_filtered_count = 0

        for model in models:
            key = (model.provider, model.model_name)
            est_cost = CostCalculator.estimate_for_model(
                estimated_input_tokens=features.estimated_token_count,
                expected_output_tokens=expected_output_tokens,
                model=model,
            )

            rejection_reason: Optional[str] = None
            if key in excluded:
                rejection_reason = "excluded_previous_attempt"
            elif not model.enabled:
                rejection_reason = "model_disabled"
            elif not model.healthy:
                rejection_reason = "provider_unhealthy"
            elif total_estimated_tokens > model.max_context_tokens:
                rejection_reason = "context_limit_exceeded"
            elif need_json and not model.supports_json:
                rejection_reason = "json_not_supported"
            elif need_reasoning and not model.supports_reasoning:
                rejection_reason = "reasoning_not_supported"
            elif model.supported_tasks and features.task_type not in model.supported_tasks:
                rejection_reason = f"task_{features.task_type}_unsupported"
            elif model.capability_score < min_capability:
                rejection_reason = (
                    f"capability_below_min ({model.capability_score:.2f} < {min_capability:.2f})"
                )
            elif est_cost > budget_cap:
                budget_filtered_count += 1
                rejection_reason = f"budget_exceeded (${est_cost:.6f} > ${budget_cap:.6f})"
            elif model.avg_latency_ms > latency_cap:
                latency_filtered_count += 1
                rejection_reason = f"latency_exceeded ({model.avg_latency_ms:.0f}ms > {latency_cap:.0f}ms)"

            if rejection_reason is not None:
                rejected_candidates.append(
                    CandidateModelScore(
                        provider=model.provider,
                        model_name=model.model_name,
                        capability_score=model.capability_score,
                        estimated_cost_usd=est_cost,
                        expected_latency_ms=model.avg_latency_ms,
                        routing_score=0.0,
                        healthy=model.healthy,
                        eligible=False,
                        rejection_reason=rejection_reason,
                    )
                )
                continue

            preliminary.append((model, est_cost))

        if not preliminary:
            raise NoEligibleModelError(
                (
                    f"No eligible model found for complexity='{complexity}', "
                    f"task='{features.task_type}', budget<=${budget_cap:.4f}, "
                    f"latency<={latency_cap:.0f}ms."
                ),
                budget_filtered_count=budget_filtered_count,
                latency_filtered_count=latency_filtered_count,
                candidates=rejected_candidates,
            )

        max_cost = max(c for _, c in preliminary) or 1e-9
        max_lat = max(m.avg_latency_ms for m, _ in preliminary) or 1.0

        weights = routing_config.scoring_weights
        weight_sum = weights.capability + weights.cost + weights.latency + weights.availability
        w_cap = weights.capability / weight_sum
        w_cost = weights.cost / weight_sum
        w_lat = weights.latency / weight_sum
        w_avail = weights.availability / weight_sum

        scored_pairs: list[tuple[ModelRegistryRecord, CandidateModelScore]] = []
        for model, est_cost in preliminary:
            # Reward capability meeting target; gently penalize over-provisioning on simple tasks
            target_cap = tier_cfg.target_capability
            if model.capability_score >= target_cap:
                overkill = max(0.0, model.capability_score - tier_cfg.max_capability)
                cap_score = max(0.0, 1.0 - overkill * 0.6)
            else:
                cap_score = max(0.0, model.capability_score / max(target_cap, 1e-6))

            cost_score = 1.0 if max_cost <= 1e-9 else max(0.0, 1.0 - (est_cost / max_cost) * 0.9)
            lat_score = max(0.0, 1.0 - (model.avg_latency_ms / max_lat) * 0.7)
            avail_score = 1.0 if model.healthy else 0.0

            routing_score = (
                w_cap * cap_score
                + w_cost * cost_score
                + w_lat * lat_score
                + w_avail * avail_score
            )

            if preferred_provider and model.provider == preferred_provider:
                routing_score += 0.08
            if (
                complexity == "simple"
                and routing_config.constraints.prefer_local_for_simple
                and model.provider == "ollama"
            ):
                routing_score += 0.05

            routing_score = round(routing_score, 4)
            scored_pairs.append(
                (
                    model,
                    CandidateModelScore(
                        provider=model.provider,
                        model_name=model.model_name,
                        capability_score=model.capability_score,
                        estimated_cost_usd=est_cost,
                        expected_latency_ms=model.avg_latency_ms,
                        routing_score=routing_score,
                        healthy=model.healthy,
                        eligible=True,
                        rejection_reason=None,
                    ),
                )
            )

        # Deterministic sort: highest routing_score, then lowest estimated cost, then lowest latency
        scored_pairs.sort(
            key=lambda item: (
                -item[1].routing_score,
                item[1].estimated_cost_usd,
                item[1].expected_latency_ms,
                item[0].model_name,
            )
        )

        best_model, best_candidate = scored_pairs[0]
        fallback_chain = [
            (m.provider, m.model_name)
            for m, _ in scored_pairs[1:]
        ]
        fallback_provider, fallback_model = (
            fallback_chain[0] if fallback_chain else (None, None)
        )

        reason = (
            f"Selected {best_model.provider}/{best_model.model_name} "
            f"(score={best_candidate.routing_score:.3f}, capability={best_model.capability_score:.2f}, "
            f"est_cost=${best_candidate.estimated_cost_usd:.6f}, "
            f"expected_latency={best_model.avg_latency_ms:.0f}ms) "
            f"for {complexity} {features.task_type} request."
        )

        all_candidates = [c for _, c in scored_pairs] + rejected_candidates
        return RoutingDecision(
            selected_provider=best_model.provider,
            selected_model=best_model.model_name,
            candidate_models=all_candidates,
            estimated_cost_usd=best_candidate.estimated_cost_usd,
            expected_latency_ms=best_candidate.expected_latency_ms,
            routing_score=best_candidate.routing_score,
            selection_reason=reason,
            fallback_model=fallback_model,
            fallback_provider=fallback_provider,
            fallback_chain=fallback_chain,
            budget_filtered_count=budget_filtered_count,
            latency_filtered_count=latency_filtered_count,
        )
