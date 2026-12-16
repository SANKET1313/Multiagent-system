"""Cost estimation, missing usage handling, and baseline savings calculations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from app.models.database_models import ModelRegistryRecord


@dataclass
class CostCalculationResult:
    actual_cost_usd: float
    baseline_highest_tier_cost_usd: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    calculation_method: str
    pricing_status: str


class CostCalculator:
    """Calculates estimated, actual, and baseline highest-tier LLM costs."""

    @staticmethod
    def compute_cost(
        input_tokens: int,
        output_tokens: int,
        input_cost_per_1k: float,
        output_cost_per_1k: float,
    ) -> float:
        safe_in = max(0, input_tokens)
        safe_out = max(0, output_tokens)
        cost = (safe_in / 1000.0) * input_cost_per_1k + (safe_out / 1000.0) * output_cost_per_1k
        return round(cost, 8)

    @classmethod
    def estimate_for_model(
        cls,
        *,
        estimated_input_tokens: int,
        expected_output_tokens: int,
        model: ModelRegistryRecord,
    ) -> float:
        return cls.compute_cost(
            estimated_input_tokens,
            expected_output_tokens,
            model.input_cost_per_1k,
            model.output_cost_per_1k,
        )

    @classmethod
    def get_highest_tier_model(
        cls, models: Iterable[ModelRegistryRecord]
    ) -> Optional[ModelRegistryRecord]:
        model_list = list(models)
        if not model_list:
            return None
        flagged = [m for m in model_list if m.is_highest_tier and m.enabled]
        if flagged:
            return max(flagged, key=lambda m: (m.output_cost_per_1k, m.capability_score))
        enabled = [m for m in model_list if m.enabled] or model_list
        return max(enabled, key=lambda m: (m.capability_score, m.output_cost_per_1k))

    @classmethod
    def compute_baseline_highest_tier_cost(
        cls,
        *,
        input_tokens: int,
        output_tokens: int,
        models: Iterable[ModelRegistryRecord],
    ) -> float:
        highest = cls.get_highest_tier_model(models)
        if highest is None:
            return 0.0
        return cls.compute_cost(
            input_tokens,
            output_tokens,
            highest.input_cost_per_1k,
            highest.output_cost_per_1k,
        )

    @classmethod
    def calculate_request_cost(
        cls,
        *,
        input_tokens: int,
        output_tokens: int,
        estimated_input_tokens: int,
        response_content: str,
        model: Optional[ModelRegistryRecord],
        all_models: Iterable[ModelRegistryRecord],
    ) -> CostCalculationResult:
        """Compute actual cost and handle missing token usage or unknown model pricing."""
        effective_in = input_tokens
        effective_out = output_tokens
        usage_missing = input_tokens == 0 and output_tokens == 0 and bool(response_content.strip())

        if usage_missing:
            effective_in = max(1, estimated_input_tokens)
            effective_out = max(1, len(response_content.strip()) // 4)

        total_tokens = effective_in + effective_out
        baseline_cost = cls.compute_baseline_highest_tier_cost(
            input_tokens=effective_in,
            output_tokens=effective_out,
            models=all_models,
        )

        if model is None:
            return CostCalculationResult(
                actual_cost_usd=0.0,
                baseline_highest_tier_cost_usd=baseline_cost,
                input_tokens=effective_in,
                output_tokens=effective_out,
                total_tokens=total_tokens,
                calculation_method="unknown_pricing",
                pricing_status="unknown",
            )

        actual_cost = cls.compute_cost(
            effective_in,
            effective_out,
            model.input_cost_per_1k,
            model.output_cost_per_1k,
        )
        method = "estimated_missing_usage" if usage_missing else "actual_provider_usage"
        return CostCalculationResult(
            actual_cost_usd=actual_cost,
            baseline_highest_tier_cost_usd=baseline_cost,
            input_tokens=effective_in,
            output_tokens=effective_out,
            total_tokens=total_tokens,
            calculation_method=method,
            pricing_status="known",
        )
