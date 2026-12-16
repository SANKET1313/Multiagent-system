"""Declarative Pydantic configuration models and startup validator for LiteLLM routing."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator
import yaml

from router.pricing import ModelPricingPer1M, resolve_model_pricing_per_1m

TierName = Literal["simple", "medium", "complex"]
RoutingModeName = Literal["classifier", "litellm_auto"]
ProviderLiteral = Literal["openai", "anthropic", "ollama"]


class RoutingConfigError(ValueError):
    """Raised when `config/routing.yaml` fails schema or consistency validation."""


class TierModelDefinition(BaseModel):
    """Concrete provider deployment behind tier aliases."""

    provider: ProviderLiteral
    litellm_model: str = Field(min_length=2)
    api_base_env: Optional[str] = None
    api_key_env: Optional[str] = None
    cost_map_key: Optional[str] = None
    input_cost_per_1m_usd: Optional[float] = Field(default=None, ge=0.0)
    output_cost_per_1m_usd: Optional[float] = Field(default=None, ge=0.0)
    timeout_seconds: Optional[float] = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _validate_provider_prefix_and_env(self) -> "TierModelDefinition":
        if self.provider == "ollama":
            if not self.litellm_model.startswith("ollama/"):
                raise ValueError(
                    f"Ollama model '{self.litellm_model}' must use 'ollama/<model>' format."
                )
            if not self.api_base_env:
                self.api_base_env = "OLLAMA_BASE_URL"
        elif self.provider == "openai" and not self.api_key_env:
            self.api_key_env = "OPENAI_API_KEY"
        elif self.provider == "anthropic" and not self.api_key_env:
            self.api_key_env = "ANTHROPIC_API_KEY"
        return self


class TierRouteDefinition(BaseModel):
    """Tier-to-alias + ordered primary/fallback chain definition."""

    alias: str = Field(min_length=2)
    cost_tier: int = Field(ge=1, le=3)
    primary: str = Field(min_length=2)
    fallbacks: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_no_self_fallback(self) -> "TierRouteDefinition":
        if self.primary in self.fallbacks:
            raise ValueError(
                f"Tier alias '{self.alias}' cannot include primary '{self.primary}' in its fallbacks."
            )
        if len(set(self.fallbacks)) != len(self.fallbacks):
            raise ValueError(f"Tier alias '{self.alias}' has duplicate fallback entries.")
        return self


class LiteLLMRoutingConfig(BaseModel):
    """Top-level `litellm_routing` schema validated strictly at startup."""

    mode: RoutingModeName = "classifier"
    confidence_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    num_retries: int = Field(default=2, ge=0, le=10)
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    cooldown_time_seconds: float = Field(default=60.0, ge=0.0)
    routing_strategy: str = "simple-shuffle"
    fallback_on_unsupported_params: bool = True
    default_tier: TierName = "medium"
    strongest_tier: TierName = "complex"
    tiers: dict[TierName, TierRouteDefinition]
    models: dict[str, TierModelDefinition] = Field(min_length=1)

    @field_validator("tiers")
    @classmethod
    def _validate_all_tiers_present(
        cls, value: dict[TierName, TierRouteDefinition]
    ) -> dict[TierName, TierRouteDefinition]:
        required = {"simple", "medium", "complex"}
        missing = required - set(value.keys())
        if missing:
            raise ValueError(f"Missing required tiers in litellm_routing.tiers: {sorted(missing)}")
        return value

    @model_validator(mode="after")
    def _validate_references(self) -> "LiteLLMRoutingConfig":
        aliases = [tier_cfg.alias for tier_cfg in self.tiers.values()]
        if len(set(aliases)) != len(aliases):
            raise ValueError("Duplicate tier aliases found in litellm_routing.tiers.")

        known_models = set(self.models.keys())
        for tier_name, tier_cfg in self.tiers.items():
            if tier_cfg.primary not in known_models:
                raise ValueError(
                    f"Tier '{tier_name}' primary model '{tier_cfg.primary}' is not defined in litellm_routing.models."
                )
            for fb in tier_cfg.fallbacks:
                if fb not in known_models:
                    raise ValueError(
                        f"Tier '{tier_name}' fallback model '{fb}' is not defined in litellm_routing.models."
                    )

        if self.default_tier not in self.tiers:
            raise ValueError(f"default_tier '{self.default_tier}' must exist in litellm_routing.tiers.")
        if self.strongest_tier not in self.tiers:
            raise ValueError(f"strongest_tier '{self.strongest_tier}' must exist in litellm_routing.tiers.")
        return self

    def resolve_pricing(self, model_key: str) -> ModelPricingPer1M:
        """Resolve per-1M pricing using LiteLLM's cost map where available."""
        model_def = self.models.get(model_key)
        if model_def is None:
            return resolve_model_pricing_per_1m(model_key)
        return resolve_model_pricing_per_1m(
            model_def.litellm_model,
            provider=model_def.provider,
            cost_map_key=model_def.cost_map_key,
            fallback_input_per_1m_usd=model_def.input_cost_per_1m_usd,
            fallback_output_per_1m_usd=model_def.output_cost_per_1m_usd,
        )

    def resolve_strongest_model_key(self) -> str:
        """Return the strongest baseline model key used for cost savings calculations."""
        return self.tiers[self.strongest_tier].primary


def format_validation_error(exc: ValidationError) -> str:
    """Format Pydantic validation errors cleanly with field paths."""
    lines = ["Invalid `litellm_routing` configuration in routing.yaml:"]
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ()))
        msg = err.get("msg", "validation error")
        lines.append(f"  - litellm_routing.{loc}: {msg}")
    return "\n".join(lines)


def load_litellm_routing_config(config_path: str | Path = "config/routing.yaml") -> LiteLLMRoutingConfig:
    """Load and strictly validate `litellm_routing` from YAML, failing fast on errors."""
    path = Path(config_path)
    if not path.exists():
        raise RoutingConfigError(f"Routing configuration file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise RoutingConfigError(f"Failed to parse YAML in {path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise RoutingConfigError(f"Routing YAML root must be a mapping in {path}")
    section = raw.get("litellm_routing")
    if not isinstance(section, dict):
        raise RoutingConfigError(f"Missing required `litellm_routing` mapping in {path}")

    try:
        return LiteLLMRoutingConfig.model_validate(section)
    except ValidationError as exc:
        raise RoutingConfigError(format_validation_error(exc)) from exc
