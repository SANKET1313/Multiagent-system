"""LiteLLM-backed per-model pricing lookup and counterfactual baseline cost calculator."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Mapping, Optional

# Avoid blocking startup on remote GitHub cost-map downloads in airgapped environments.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm


@dataclass(frozen=True, slots=True)
class ModelPricingPer1M:
    """Resolved per-1M-token USD pricing for a model."""

    model: str
    input_cost_per_1m_usd: float
    output_cost_per_1m_usd: float
    source: str


_FAMILY_COST_MAP_HINTS: dict[str, tuple[str, ...]] = {
    "claude-3-5-haiku-latest": (
        "anthropic/claude-3-5-haiku-latest",
        "anthropic.claude-3-5-haiku-20241022-v1:0",
        "claude-haiku-4-5",
    ),
    "claude-3-7-sonnet-latest": (
        "anthropic/claude-3-7-sonnet-latest",
        "anthropic.claude-3-7-sonnet-20250219-v1:0",
        "claude-sonnet-latest",
        "claude-sonnet-4-5",
    ),
    "claude-3-5-sonnet-latest": (
        "anthropic.claude-3-5-sonnet-20241022-v2:0",
        "claude-sonnet-4-5",
    ),
}


def _candidate_cost_keys(litellm_model: str, explicit_key: Optional[str] = None) -> list[str]:
    candidates: list[str] = []
    if explicit_key:
        candidates.append(explicit_key)
    candidates.append(litellm_model)
    bare = litellm_model.split("/", 1)[-1]
    if bare not in candidates:
        candidates.append(bare)
    for hint in _FAMILY_COST_MAP_HINTS.get(bare, ()):
        if hint not in candidates:
            candidates.append(hint)
    return candidates


def resolve_model_pricing_per_1m(
    litellm_model: str,
    *,
    provider: Optional[str] = None,
    cost_map_key: Optional[str] = None,
    fallback_input_per_1m_usd: Optional[float] = None,
    fallback_output_per_1m_usd: Optional[float] = None,
) -> ModelPricingPer1M:
    """Resolve input/output pricing per 1M tokens from `litellm.model_cost` first."""
    cost_map: Mapping[str, Any] = getattr(litellm, "model_cost", {}) or {}
    for key in _candidate_cost_keys(litellm_model, cost_map_key):
        entry = cost_map.get(key)
        if isinstance(entry, Mapping) and (
            entry.get("input_cost_per_token") is not None
            or entry.get("output_cost_per_token") is not None
        ):
            in_per_tok = float(entry.get("input_cost_per_token") or 0.0)
            out_per_tok = float(entry.get("output_cost_per_token") or 0.0)
            return ModelPricingPer1M(
                model=litellm_model,
                input_cost_per_1m_usd=round(in_per_tok * 1_000_000.0, 6),
                output_cost_per_1m_usd=round(out_per_tok * 1_000_000.0, 6),
                source=f"litellm.model_cost[{key}]",
            )

    inferred_provider = (provider or (litellm_model.split("/", 1)[0] if "/" in litellm_model else "")).lower()
    if inferred_provider == "ollama" and fallback_input_per_1m_usd is None and fallback_output_per_1m_usd is None:
        return ModelPricingPer1M(
            model=litellm_model,
            input_cost_per_1m_usd=0.0,
            output_cost_per_1m_usd=0.0,
            source="local_ollama",
        )

    return ModelPricingPer1M(
        model=litellm_model,
        input_cost_per_1m_usd=float(fallback_input_per_1m_usd or 0.0),
        output_cost_per_1m_usd=float(fallback_output_per_1m_usd or 0.0),
        source="yaml_fallback",
    )


def compute_token_cost_usd(
    *,
    prompt_tokens: int,
    completion_tokens: int,
    pricing: ModelPricingPer1M,
    completion_response: Any = None,
) -> float:
    """Compute request cost via `litellm.completion_cost` when supported, else from resolved rates."""
    if completion_response is not None:
        try:
            computed = float(litellm.completion_cost(completion_response=completion_response))
            if computed > 0.0 or (prompt_tokens == 0 and completion_tokens == 0):
                return round(computed, 8)
        except Exception:
            pass

    cost = (max(0, prompt_tokens) / 1_000_000.0) * pricing.input_cost_per_1m_usd + (
        max(0, completion_tokens) / 1_000_000.0
    ) * pricing.output_cost_per_1m_usd
    return round(cost, 8)
