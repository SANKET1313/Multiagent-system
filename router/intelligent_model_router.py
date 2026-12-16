"""Intelligent 4-tier model router with capability, availability, context, latency, and cost awareness."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator
import yaml

from classifier.prompt_complexity_classifier import (
    COMPLEXITY_CATEGORIES,
    ComplexityCategory,
    PromptClassificationOutput,
)
from router.pricing import resolve_model_pricing_per_1m

_DEFAULT_MODELS_PATH = Path("config/models.yaml")
_DEFAULT_ROUTING_PATH = Path("config/routing.yaml")


class PlaygroundCategoryRouteConfig(BaseModel):
    """Declarative model preferences for a single complexity category."""

    label: str = Field(min_length=2)
    primary: str = Field(min_length=2)  # "provider/model_name"
    fallbacks: list[str] = Field(default_factory=list)
    require_reasoning: bool = False
    min_capability: float = Field(default=0.25, ge=0.0, le=1.0)
    expected_output_tokens: int = Field(default=512, ge=32, le=32768)


class PlaygroundRoutingConfig(BaseModel):
    """Admin-configurable routing policy mapping complexity categories to model selections."""

    auto_routing_default: bool = True
    safe_default_model: str = "openai/gpt-4o-mini"
    prefer_available_credentials: bool = False
    max_fallbacks: int = Field(default=3, ge=0, le=10)
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    categories: dict[ComplexityCategory, PlaygroundCategoryRouteConfig]

    @field_validator("categories")
    @classmethod
    def _ensure_all_categories(
        cls, value: dict[ComplexityCategory, PlaygroundCategoryRouteConfig]
    ) -> dict[ComplexityCategory, PlaygroundCategoryRouteConfig]:
        missing = set(COMPLEXITY_CATEGORIES) - set(value.keys())
        if missing:
            raise ValueError(f"Missing playground_routing.categories entries: {sorted(missing)}")
        return value

    @model_validator(mode="after")
    def _validate_safe_default(self) -> "PlaygroundRoutingConfig":
        if "/" not in self.safe_default_model:
            raise ValueError(
                f"safe_default_model '{self.safe_default_model}' must use 'provider/model_name' format."
            )
        return self


@dataclass(slots=True)
class RegisteredModelInfo:
    """Unified runtime representation of a configurable model across providers."""

    provider: str
    model_name: str
    display_name: str
    tier: str
    capability_score: float
    input_cost_per_1k: float
    output_cost_per_1k: float
    avg_latency_ms: float
    max_context_tokens: int
    supports_json: bool = True
    supports_reasoning: bool = False
    supports_vision: bool = False
    supported_tasks: list[str] = field(default_factory=list)
    enabled: bool = True
    healthy: bool = True

    @property
    def full_id(self) -> str:
        return f"{self.provider}/{self.model_name}"

    @property
    def litellm_model(self) -> str:
        if self.provider == "ollama" and not self.model_name.startswith("ollama/"):
            return f"ollama/{self.model_name}"
        if self.provider == "anthropic" and not self.model_name.startswith("anthropic/"):
            return f"anthropic/{self.model_name}"
        if self.provider == "openai" and not self.model_name.startswith("openai/"):
            return f"openai/{self.model_name}"
        return self.model_name

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "id": self.full_id,
            "provider": self.provider,
            "model_name": self.model_name,
            "display_name": self.display_name,
            "tier": self.tier,
            "capability_score": self.capability_score,
            "input_cost_per_1k": self.input_cost_per_1k,
            "output_cost_per_1k": self.output_cost_per_1k,
            "input_cost_per_1m": round(self.input_cost_per_1k * 1000.0, 4),
            "output_cost_per_1m": round(self.output_cost_per_1k * 1000.0, 4),
            "avg_latency_ms": self.avg_latency_ms,
            "max_context_tokens": self.max_context_tokens,
            "supports_json": self.supports_json,
            "supports_reasoning": self.supports_reasoning,
            "supports_vision": self.supports_vision,
            "supported_tasks": list(self.supported_tasks),
            "enabled": self.enabled,
            "healthy": self.healthy,
        }


@dataclass(slots=True)
class ModelSelectionResult:
    """Selected primary model, fallback chain, pre-call cost estimate, and decision explanation."""

    complexity: ComplexityCategory
    selected_model: str  # canonical "provider/model_name"
    model_name: str
    provider: str
    litellm_model: str
    display_name: str
    fallback_chain: list[RegisteredModelInfo]
    selected_entry: RegisteredModelInfo
    estimated_input_tokens: int
    estimated_output_tokens: int
    estimated_cost_usd: float
    routing_reason: str
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    auto_routed: bool = True


_VISION_CAPABLE_HINTS = ("gpt-4o", "claude-3-5", "claude-3-7", "claude-sonnet", "claude-haiku")


def default_playground_routing_config() -> PlaygroundRoutingConfig:
    """Safe default config used only when YAML section is absent."""
    return PlaygroundRoutingConfig(
        auto_routing_default=True,
        safe_default_model="openai/gpt-4o-mini",
        prefer_available_credentials=False,
        max_fallbacks=3,
        timeout_seconds=30.0,
        categories={
            "SIMPLE": PlaygroundCategoryRouteConfig(
                label="Economical / Fast Model",
                primary="ollama/llama3.2:3b",
                fallbacks=["openai/gpt-4o-mini", "anthropic/claude-3-5-haiku-latest"],
                require_reasoning=False,
                min_capability=0.25,
                expected_output_tokens=250,
            ),
            "MEDIUM": PlaygroundCategoryRouteConfig(
                label="Balanced Model",
                primary="openai/gpt-4o-mini",
                fallbacks=["anthropic/claude-3-5-haiku-latest", "ollama/qwen2.5:14b"],
                require_reasoning=False,
                min_capability=0.50,
                expected_output_tokens=600,
            ),
            "COMPLEX": PlaygroundCategoryRouteConfig(
                label="Advanced Model",
                primary="openai/gpt-4o",
                fallbacks=["anthropic/claude-3-7-sonnet-latest", "ollama/qwen2.5:14b"],
                require_reasoning=False,
                min_capability=0.75,
                expected_output_tokens=1200,
            ),
            "REASONING": PlaygroundCategoryRouteConfig(
                label="High-Reasoning Model",
                primary="anthropic/claude-3-7-sonnet-latest",
                fallbacks=["openai/gpt-4o", "ollama/qwen2.5:14b"],
                require_reasoning=True,
                min_capability=0.80,
                expected_output_tokens=1600,
            ),
        },
    )


def load_playground_routing_config(
    routing_yaml_path: str | Path = _DEFAULT_ROUTING_PATH,
) -> PlaygroundRoutingConfig:
    """Load `playground_routing` from YAML, falling back cleanly if section is omitted."""
    path = Path(routing_yaml_path)
    if not path.exists():
        return default_playground_routing_config()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict) or "playground_routing" not in raw:
        return default_playground_routing_config()
    try:
        return PlaygroundRoutingConfig.model_validate(raw["playground_routing"])
    except ValidationError as exc:
        raise ValueError(f"Invalid playground_routing configuration in {path}: {exc}") from exc


def save_playground_routing_config(
    new_cfg: PlaygroundRoutingConfig,
    routing_yaml_path: str | Path = _DEFAULT_ROUTING_PATH,
) -> None:
    """Persist updated `playground_routing` config into YAML without disturbing sibling sections."""
    path = Path(routing_yaml_path)
    raw: dict[str, Any] = {}
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if isinstance(loaded, dict):
            raw = loaded
    raw["playground_routing"] = new_cfg.model_dump(mode="json")
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")


def load_registered_models_from_yaml(
    models_yaml_path: str | Path = _DEFAULT_MODELS_PATH,
) -> list[RegisteredModelInfo]:
    """Load configurable multi-provider models from YAML enriched with LiteLLM pricing."""
    path = Path(models_yaml_path)
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries = raw.get("models") if isinstance(raw, dict) else []
    models: list[RegisteredModelInfo] = []
    for item in entries or []:
        if not isinstance(item, Mapping):
            continue
        provider = str(item.get("provider", "openai")).strip().lower()
        model_name = str(item.get("model_name", "")).strip()
        if not model_name:
            continue
        supports_vision = bool(
            item.get("supports_vision", any(h in model_name.lower() for h in _VISION_CAPABLE_HINTS))
        )
        in_1k = item.get("input_cost_per_1k")
        out_1k = item.get("output_cost_per_1k")
        if in_1k is None or out_1k is None:
            resolved = resolve_model_pricing_per_1m(f"{provider}/{model_name}", provider=provider)
            in_1k = resolved.input_cost_per_1m_usd / 1000.0
            out_1k = resolved.output_cost_per_1m_usd / 1000.0
        models.append(
            RegisteredModelInfo(
                provider=provider,
                model_name=model_name,
                display_name=str(item.get("display_name") or model_name),
                tier=str(item.get("tier") or "medium"),
                capability_score=float(item.get("capability_score") or 0.5),
                input_cost_per_1k=float(in_1k),
                output_cost_per_1k=float(out_1k),
                avg_latency_ms=float(item.get("avg_latency_ms") or 1000.0),
                max_context_tokens=int(item.get("max_context_tokens") or 8192),
                supports_json=bool(item.get("supports_json", True)),
                supports_reasoning=bool(item.get("supports_reasoning", False)),
                supports_vision=supports_vision,
                supported_tasks=list(item.get("supported_tasks") or []),
                enabled=bool(item.get("enabled", True)),
                healthy=bool(item.get("healthy", True)),
            )
        )
    return models


def models_from_db_records(records: Iterable[Any]) -> list[RegisteredModelInfo]:
    """Convert ORM ModelRegistryRecord rows into RegisteredModelInfo objects."""
    result: list[RegisteredModelInfo] = []
    for rec in records:
        name = str(rec.model_name)
        result.append(
            RegisteredModelInfo(
                provider=str(rec.provider).lower(),
                model_name=name,
                display_name=str(rec.display_name),
                tier=str(rec.tier),
                capability_score=float(rec.capability_score),
                input_cost_per_1k=float(rec.input_cost_per_1k),
                output_cost_per_1k=float(rec.output_cost_per_1k),
                avg_latency_ms=float(rec.avg_latency_ms),
                max_context_tokens=int(rec.max_context_tokens),
                supports_json=bool(rec.supports_json),
                supports_reasoning=bool(rec.supports_reasoning),
                supports_vision=any(h in name.lower() for h in _VISION_CAPABLE_HINTS),
                supported_tasks=list(rec.supported_tasks or []),
                enabled=bool(rec.enabled),
                healthy=bool(rec.healthy),
            )
        )
    return result


class NoEligiblePlaygroundModelError(RuntimeError):
    """Raised when no configured model satisfies context, availability, or capability constraints."""


class IntelligentModelRouter:
    """Selects optimal LLM and ordered fallbacks from complexity, availability, capabilities, latency, and cost."""

    def __init__(
        self,
        *,
        config: Optional[PlaygroundRoutingConfig] = None,
        models: Optional[list[RegisteredModelInfo]] = None,
    ) -> None:
        self.config = config or load_playground_routing_config()
        self._models = models if models is not None else load_registered_models_from_yaml()

    def get_models(self, models_override: Optional[list[RegisteredModelInfo]] = None) -> list[RegisteredModelInfo]:
        return list(models_override if models_override is not None else self._models)

    @staticmethod
    def _has_provider_credentials(provider: str) -> bool:
        prov = provider.lower()
        if prov == "ollama":
            return True
        if prov == "openai":
            k = os.getenv("OPENAI_API_KEY", "")
            return bool(k and not k.startswith("your-") and k != "change-me")
        if prov == "anthropic":
            k = os.getenv("ANTHROPIC_API_KEY", "")
            return bool(k and not k.startswith("your-") and k != "change-me")
        return True

    @staticmethod
    def estimate_cost(
        entry: RegisteredModelInfo,
        *,
        estimated_input_tokens: int,
        expected_output_tokens: int,
    ) -> float:
        cost = (max(0, estimated_input_tokens) / 1000.0) * entry.input_cost_per_1k + (
            max(0, expected_output_tokens) / 1000.0
        ) * entry.output_cost_per_1k
        return round(cost, 8)

    @staticmethod
    def _match_model(identifier: str, models: list[RegisteredModelInfo]) -> Optional[RegisteredModelInfo]:
        clean = identifier.strip()
        for m in models:
            if m.full_id == clean or m.model_name == clean:
                return m
        return None

    def _is_eligible(
        self,
        m: RegisteredModelInfo,
        *,
        total_tokens_needed: int,
        require_vision: bool,
        require_reasoning: bool,
        check_credentials: bool,
    ) -> tuple[bool, Optional[str]]:
        if not m.enabled:
            return False, "disabled"
        if not m.healthy:
            return False, "unhealthy"
        if m.max_context_tokens < total_tokens_needed:
            return False, f"context_window ({m.max_context_tokens} < {total_tokens_needed})"
        if require_vision and not m.supports_vision:
            return False, "missing_vision_capability"
        if check_credentials and not self._has_provider_credentials(m.provider):
            return False, "missing_provider_credentials"
        if require_reasoning and not m.supports_reasoning and m.capability_score < 0.7:
            return False, "insufficient_reasoning_capability"
        return True, None

    def select_model(
        self,
        *,
        classification: Optional[PromptClassificationOutput],
        estimated_input_tokens: int,
        max_tokens: Optional[int] = None,
        auto_routing: bool = True,
        manual_model: Optional[str] = None,
        require_vision: bool = False,
        preferred_provider: Optional[str] = None,
        max_cost_usd: Optional[float] = None,
        classification_failed: bool = False,
        models_override: Optional[list[RegisteredModelInfo]] = None,
        check_credentials: Optional[bool] = None,
    ) -> ModelSelectionResult:
        """Select optimal model + ordered fallbacks while logging eligibility & fallback reasons."""
        catalog = self.get_models(models_override)
        if not catalog:
            raise NoEligiblePlaygroundModelError("No models are configured in the model registry.")

        use_cred_check = (
            self.config.prefer_available_credentials
            if check_credentials is None
            else bool(check_credentials)
        )

        # Classification failure -> route safely to configurable default model & eligible fallbacks
        if classification is None or classification_failed:
            safe_cat: ComplexityCategory = "MEDIUM"
            cat_cfg = self.config.categories[safe_cat]
            exp_out = min(max_tokens or cat_cfg.expected_output_tokens, cat_cfg.expected_output_tokens)
            total_needed = estimated_input_tokens + exp_out
            ordered_ids = [self.config.safe_default_model, cat_cfg.primary, *cat_cfg.fallbacks]
            eligible = self._build_candidate_chain(
                ordered_ids,
                catalog,
                total_needed=total_needed,
                require_vision=require_vision,
                require_reasoning=False,
                preferred_provider=preferred_provider,
                max_cost_usd=max_cost_usd,
                check_credentials=use_cred_check,
            )
            if not eligible:
                raise NoEligiblePlaygroundModelError(
                    "Classification failed and no eligible safe default model satisfied constraints."
                )
            primary = eligible[0]
            return ModelSelectionResult(
                complexity=safe_cat,
                selected_model=primary.full_id,
                model_name=primary.model_name,
                provider=primary.provider,
                litellm_model=primary.litellm_model,
                display_name=primary.display_name,
                fallback_chain=eligible[1 : 1 + self.config.max_fallbacks],
                selected_entry=primary,
                estimated_input_tokens=estimated_input_tokens,
                estimated_output_tokens=exp_out,
                estimated_cost_usd=self.estimate_cost(
                    primary,
                    estimated_input_tokens=estimated_input_tokens,
                    expected_output_tokens=exp_out,
                ),
                routing_reason=(
                    f"Classification failed; routed to configurable safe default candidate '{primary.full_id}'."
                ),
                fallback_used=(primary.full_id != self.config.safe_default_model),
                fallback_reason="classification_failed_safe_default",
                auto_routed=True,
            )

        complexity = classification.complexity
        cat_cfg = self.config.categories[complexity]
        exp_out = min(max_tokens or cat_cfg.expected_output_tokens, cat_cfg.expected_output_tokens)
        total_needed = estimated_input_tokens + exp_out

        # Manual model mode
        if not auto_routing and manual_model:
            explicit = self._match_model(manual_model, catalog)
            if explicit is None:
                raise NoEligiblePlaygroundModelError(
                    f"Requested manual model '{manual_model}' does not exist in model registry."
                )
            ok, reject_reason = self._is_eligible(
                explicit,
                total_tokens_needed=total_needed,
                require_vision=require_vision,
                require_reasoning=False,
                check_credentials=use_cred_check,
            )
            if not ok:
                # Try eligible fallbacks for this complexity if manual selection is unavailable
                ordered_ids = [cat_cfg.primary, *cat_cfg.fallbacks]
                eligible = self._build_candidate_chain(
                    ordered_ids,
                    catalog,
                    total_needed=total_needed,
                    require_vision=require_vision,
                    require_reasoning=False,
                    preferred_provider=preferred_provider,
                    max_cost_usd=max_cost_usd,
                    check_credentials=use_cred_check,
                )
                if not eligible:
                    raise NoEligiblePlaygroundModelError(
                        f"Selected model '{explicit.full_id}' unavailable ({reject_reason}) and no fallback is eligible."
                    )
                chosen = eligible[0]
                return ModelSelectionResult(
                    complexity=complexity,
                    selected_model=chosen.full_id,
                    model_name=chosen.model_name,
                    provider=chosen.provider,
                    litellm_model=chosen.litellm_model,
                    display_name=chosen.display_name,
                    fallback_chain=eligible[1 : 1 + self.config.max_fallbacks],
                    selected_entry=chosen,
                    estimated_input_tokens=estimated_input_tokens,
                    estimated_output_tokens=exp_out,
                    estimated_cost_usd=self.estimate_cost(
                        chosen,
                        estimated_input_tokens=estimated_input_tokens,
                        expected_output_tokens=exp_out,
                    ),
                    routing_reason=(
                        f"Manual model '{explicit.full_id}' unavailable ({reject_reason}); "
                        f"fell back to '{chosen.full_id}'."
                    ),
                    fallback_used=True,
                    fallback_reason=f"primary_unavailable:{reject_reason}",
                    auto_routed=False,
                )

            fallbacks = self._build_candidate_chain(
                cat_cfg.fallbacks,
                catalog,
                total_needed=total_needed,
                require_vision=require_vision,
                require_reasoning=False,
                preferred_provider=preferred_provider,
                max_cost_usd=max_cost_usd,
                check_credentials=use_cred_check,
                exclude_ids={explicit.full_id},
            )
            return ModelSelectionResult(
                complexity=complexity,
                selected_model=explicit.full_id,
                model_name=explicit.model_name,
                provider=explicit.provider,
                litellm_model=explicit.litellm_model,
                display_name=explicit.display_name,
                fallback_chain=fallbacks[: self.config.max_fallbacks],
                selected_entry=explicit,
                estimated_input_tokens=estimated_input_tokens,
                estimated_output_tokens=exp_out,
                estimated_cost_usd=self.estimate_cost(
                    explicit,
                    estimated_input_tokens=estimated_input_tokens,
                    expected_output_tokens=exp_out,
                ),
                routing_reason=(
                    f"Manual selection active for '{explicit.full_id}' (classified as {complexity})."
                ),
                fallback_used=False,
                auto_routed=False,
            )

        # Auto Routing mode: evaluate primary preference + fallbacks + multi-criteria scoring
        ordered_ids = [cat_cfg.primary, *cat_cfg.fallbacks, self.config.safe_default_model]
        preferred_entry = self._match_model(cat_cfg.primary, catalog)
        preferred_unavailable_reason: Optional[str] = None
        if preferred_entry is not None:
            ok, rej = self._is_eligible(
                preferred_entry,
                total_tokens_needed=total_needed,
                require_vision=require_vision,
                require_reasoning=cat_cfg.require_reasoning,
                check_credentials=use_cred_check,
            )
            if ok and max_cost_usd is not None:
                est = self.estimate_cost(
                    preferred_entry,
                    estimated_input_tokens=estimated_input_tokens,
                    expected_output_tokens=exp_out,
                )
                if est > max_cost_usd:
                    ok = False
                    rej = f"estimated_cost ${est:.5f} > max_cost ${max_cost_usd:.5f}"
            if not ok:
                preferred_unavailable_reason = rej

        eligible = self._build_candidate_chain(
            ordered_ids,
            catalog,
            total_needed=total_needed,
            require_vision=require_vision,
            require_reasoning=cat_cfg.require_reasoning,
            preferred_provider=preferred_provider,
            max_cost_usd=max_cost_usd,
            check_credentials=use_cred_check,
        )
        # Relax reasoning constraint only if zero models passed strict reasoning gate
        if not eligible and cat_cfg.require_reasoning:
            eligible = self._build_candidate_chain(
                ordered_ids,
                catalog,
                total_needed=total_needed,
                require_vision=require_vision,
                require_reasoning=False,
                preferred_provider=preferred_provider,
                max_cost_usd=max_cost_usd,
                check_credentials=use_cred_check,
            )

        if not eligible:
            raise NoEligiblePlaygroundModelError(
                f"No eligible models available for {complexity} (tokens={total_needed}, vision={require_vision})."
            )

        primary = eligible[0]
        pre_fallback_used = bool(
            preferred_entry is not None and primary.full_id != preferred_entry.full_id
        )
        fallback_reason = (
            f"preferred_model_unavailable({preferred_unavailable_reason})"
            if pre_fallback_used and preferred_unavailable_reason
            else None
        )
        est_cost = self.estimate_cost(
            primary,
            estimated_input_tokens=estimated_input_tokens,
            expected_output_tokens=exp_out,
        )

        if pre_fallback_used and preferred_entry is not None:
            routing_reason = (
                f"Complexity={complexity} ({cat_cfg.label}); preferred model "
                f"'{preferred_entry.full_id}' skipped ({preferred_unavailable_reason}); "
                f"selected fallback '{primary.full_id}' (capability={primary.capability_score:.2f}, "
                f"latency={primary.avg_latency_ms:.0f}ms)."
            )
        else:
            routing_reason = (
                f"Complexity={complexity} ({cat_cfg.label}) matched '{primary.full_id}' "
                f"(provider={primary.provider}, capability={primary.capability_score:.2f}, "
                f"est_cost=${est_cost:.6f}, latency={primary.avg_latency_ms:.0f}ms)."
            )

        return ModelSelectionResult(
            complexity=complexity,
            selected_model=primary.full_id,
            model_name=primary.model_name,
            provider=primary.provider,
            litellm_model=primary.litellm_model,
            display_name=primary.display_name,
            fallback_chain=eligible[1 : 1 + self.config.max_fallbacks],
            selected_entry=primary,
            estimated_input_tokens=estimated_input_tokens,
            estimated_output_tokens=exp_out,
            estimated_cost_usd=est_cost,
            routing_reason=routing_reason,
            fallback_used=pre_fallback_used,
            fallback_reason=fallback_reason,
            auto_routed=True,
        )

    def _build_candidate_chain(
        self,
        ordered_ids: list[str],
        catalog: list[RegisteredModelInfo],
        *,
        total_needed: int,
        require_vision: bool,
        require_reasoning: bool,
        preferred_provider: Optional[str],
        max_cost_usd: Optional[float],
        check_credentials: bool,
        exclude_ids: Optional[set[str]] = None,
    ) -> list[RegisteredModelInfo]:
        seen: set[str] = set(exclude_ids or set())
        candidates: list[RegisteredModelInfo] = []

        # 1. Explicit ordered candidates from config
        for ident in ordered_ids:
            entry = self._match_model(ident, catalog)
            if entry is None or entry.full_id in seen:
                continue
            ok, _ = self._is_eligible(
                entry,
                total_tokens_needed=total_needed,
                require_vision=require_vision,
                require_reasoning=require_reasoning,
                check_credentials=check_credentials,
            )
            if ok and max_cost_usd is not None:
                est = self.estimate_cost(
                    entry,
                    estimated_input_tokens=max(1, total_needed // 2),
                    expected_output_tokens=max(1, total_needed // 2),
                )
                if est > max_cost_usd:
                    ok = False
            if ok:
                candidates.append(entry)
                seen.add(entry.full_id)

        # 2. Remaining eligible catalog models ranked by capability/cost/latency/provider preference
        extras: list[tuple[float, RegisteredModelInfo]] = []
        for entry in catalog:
            if entry.full_id in seen:
                continue
            ok, _ = self._is_eligible(
                entry,
                total_tokens_needed=total_needed,
                require_vision=require_vision,
                require_reasoning=require_reasoning,
                check_credentials=check_credentials,
            )
            if not ok:
                continue
            cost_penalty = entry.output_cost_per_1k * 10.0
            lat_penalty = entry.avg_latency_ms / 5000.0
            prov_bonus = 0.25 if (preferred_provider and entry.provider == preferred_provider.lower()) else 0.0
            score = entry.capability_score + prov_bonus - cost_penalty - lat_penalty
            extras.append((score, entry))

        extras.sort(key=lambda pair: pair[0], reverse=True)
        for _, entry in extras:
            candidates.append(entry)

        # Put preferred provider first if explicitly requested and eligible
        if preferred_provider:
            pref = preferred_provider.lower()
            candidates.sort(key=lambda m: 0 if m.provider == pref else 1)

        return candidates
