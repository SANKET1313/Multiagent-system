"""LiteLLM Router integration, YAML config validation, and OpenAI-compatible gateway."""

from router.config import (
    LiteLLMRoutingConfig,
    RoutingConfigError,
    TierModelDefinition,
    TierRouteDefinition,
    load_litellm_routing_config,
)
from router.litellm_router import (
    RoutedCompletionResult,
    RoutingDecisionSummary,
    TierRouter,
    TierSelection,
    build_litellm_model_list,
    normalize_max_cost_tier,
)
from router.pricing import ModelPricingPer1M, compute_token_cost_usd, resolve_model_pricing_per_1m

__all__ = [
    "LiteLLMRoutingConfig",
    "ModelPricingPer1M",
    "RoutedCompletionResult",
    "RoutingConfigError",
    "RoutingDecisionSummary",
    "TierModelDefinition",
    "TierRouteDefinition",
    "TierRouter",
    "TierSelection",
    "build_litellm_model_list",
    "compute_token_cost_usd",
    "load_litellm_routing_config",
    "normalize_max_cost_tier",
    "resolve_model_pricing_per_1m",
]
