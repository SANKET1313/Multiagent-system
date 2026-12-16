"""LiteLLM-backed complexity router supporting classifier and litellm_auto modes."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
import time
from typing import Any, Mapping, Optional, Sequence

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm
from litellm import Router

from classifier.features import combine_prompt_and_messages, extract_prompt_features
from classifier.model import ClassificationResult, ComplexityClassifier

from router.config import LiteLLMRoutingConfig, TierName
from router.pricing import compute_token_cost_usd

logger = logging.getLogger("autopilot.router")

TIER_RANK: dict[TierName, int] = {"simple": 1, "medium": 2, "complex": 3}
RANK_TO_TIER: dict[int, TierName] = {1: "simple", 2: "medium", 3: "complex"}


@dataclass(slots=True)
class TierSelection:
    """Target model alias and ordered fallback chain for a resolved tier."""

    tier: TierName
    target_alias: str
    primary_model: str
    fallback_models: list[str]
    cost_tier: int
    forced_model: Optional[str] = None
    constraint_applied: bool = False
    constraint_reason: Optional[str] = None


@dataclass(slots=True)
class RoutingDecisionSummary:
    """Combined complexity prediction + tier selection explanation."""

    tier: TierName
    score: float
    confidence: float
    classifier_latency_ms: float
    escalated: bool
    escalation_reason: Optional[str]
    routing_mode_configured: str
    routing_mode_used: str
    selection: TierSelection
    reason: str
    features: dict[str, Any] = field(default_factory=dict)
    classification: Optional[ClassificationResult] = None


@dataclass(slots=True)
class RoutedCompletionResult:
    """Normalized execution output and telemetry returned by TierRouter.acompletion."""

    decision: RoutingDecisionSummary
    response: Any
    routed_model: str
    routed_provider: str
    fallback_used: bool
    retry_count: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    baseline_cost_usd: float
    latency_ms: float
    content: str


def normalize_max_cost_tier(value: Optional[int | str]) -> Optional[int]:
    """Normalize `max_cost_tier` from integer (1..3) or name ('simple'|'medium'|'complex')."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError("max_cost_tier cannot be a boolean")
    if isinstance(value, int):
        if value not in RANK_TO_TIER:
            raise ValueError(f"max_cost_tier integer must be in {{1, 2, 3}}, got {value}")
        return value
    raw = str(value).strip().lower()
    if raw.isdigit():
        num = int(raw)
        if num not in RANK_TO_TIER:
            raise ValueError(f"max_cost_tier must be in {{1, 2, 3}}, got {num}")
        return num
    if raw == "moderate":
        raw = "medium"
    if raw in TIER_RANK:
        return TIER_RANK[raw]  # type: ignore[index]
    raise ValueError(
        f"Invalid max_cost_tier '{value}'. Expected 1/2/3 or 'simple'/'medium'/'complex'."
    )


def _litellm_params_for_model(
    model_def_dict: Mapping[str, Any],
    *,
    default_timeout: float,
) -> dict[str, Any]:
    """Construct `litellm_params` using environment variables only (never hardcoding keys)."""
    params: dict[str, Any] = {
        "model": str(model_def_dict["litellm_model"]),
        "timeout": float(model_def_dict.get("timeout_seconds") or default_timeout),
    }
    provider = str(model_def_dict["provider"]).lower()
    if provider == "ollama":
        base_env = str(model_def_dict.get("api_base_env") or "OLLAMA_BASE_URL")
        params["api_base"] = os.getenv(base_env, "http://localhost:11434")
    else:
        key_env = model_def_dict.get("api_key_env")
        if key_env:
            env_val = os.getenv(str(key_env))
            if env_val:
                params["api_key"] = env_val
    return params


def build_litellm_model_list(
    config: LiteLLMRoutingConfig,
    *,
    include_auto_router: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, list[str]]]]:
    """Build LiteLLM Router `model_list` (tier aliases + concrete models) and `fallbacks`."""
    model_list: list[dict[str, Any]] = []
    fallbacks: list[dict[str, list[str]]] = []

    # 1. Register virtual tier aliases (`tier-simple`, `tier-medium`, `tier-complex`).
    for tier_name in ("simple", "medium", "complex"):
        tier_cfg = config.tiers[tier_name]  # type: ignore[index]
        primary_def = config.models[tier_cfg.primary].model_dump()
        model_list.append(
            {
                "model_name": tier_cfg.alias,
                "litellm_params": _litellm_params_for_model(
                    primary_def, default_timeout=config.timeout_seconds
                ),
                "model_info": {
                    "tier": "free" if primary_def["provider"] == "ollama" else "paid",
                    "pricing_provider": primary_def["provider"],
                },
            }
        )
        if tier_cfg.fallbacks:
            fallbacks.append({tier_cfg.alias: list(tier_cfg.fallbacks)})

    # 2. Register concrete model keys (for fallbacks and `x-force-model` overrides).
    seen_names: set[str] = {tier_cfg.alias for tier_cfg in config.tiers.values()}
    for model_key, model_def in config.models.items():
        params = _litellm_params_for_model(
            model_def.model_dump(), default_timeout=config.timeout_seconds
        )
        model_info_entry = {
            "tier": "free" if model_def.provider == "ollama" else "paid",
            "pricing_provider": model_def.provider,
        }
        model_list.append(
            {
                "model_name": model_key,
                "litellm_params": dict(params),
                "model_info": dict(model_info_entry),
            }
        )
        seen_names.add(model_key)

        bare_name = model_def.litellm_model.split("/", 1)[-1]
        if bare_name not in seen_names:
            model_list.append(
                {
                    "model_name": bare_name,
                    "litellm_params": dict(params),
                    "model_info": dict(model_info_entry),
                }
            )
            seen_names.add(bare_name)

    # 3. Register LiteLLM ComplexityRouter strategy entry when available.
    if include_auto_router:
        model_list.append(
            {
                "model_name": "litellm-auto",
                "litellm_params": {
                    "model": "auto_router/complexity_router",
                    "complexity_router_config": {
                        "tiers": {
                            "SIMPLE": config.tiers["simple"].alias,
                            "MEDIUM": config.tiers["medium"].alias,
                            "COMPLEX": config.tiers["complex"].alias,
                            "REASONING": config.tiers["complex"].alias,
                        }
                    },
                    "complexity_router_default_model": config.tiers[config.default_tier].alias,
                },
            }
        )

    return model_list, fallbacks


def _extract_provider_and_model(
    model_name: str,
    config: LiteLLMRoutingConfig,
) -> tuple[str, str]:
    clean = str(model_name or "").strip()
    if clean in config.models:
        return config.models[clean].provider, clean
    for key, entry in config.models.items():
        if entry.litellm_model == clean or entry.litellm_model.split("/", 1)[-1] == clean:
            return entry.provider, key
    if "/" in clean:
        prov, _ = clean.split("/", 1)
        return prov.lower(), clean
    lowered = clean.lower()
    if "claude" in lowered:
        return "anthropic", clean
    if "gpt" in lowered or lowered.startswith("o1") or lowered.startswith("o3"):
        return "openai", clean
    return "ollama", clean


class TierRouter:
    """Routes prompts to LiteLLM tier aliases with retries, fallbacks, and auto-router fallback."""

    def __init__(
        self,
        *,
        config: LiteLLMRoutingConfig,
        classifier: Optional[ComplexityClassifier] = None,
        router_instance: Optional[Router] = None,
    ) -> None:
        self.config = config
        self.classifier = classifier or ComplexityClassifier(
            confidence_threshold=config.confidence_threshold
        )
        self._auto_strategy: Any = None
        self.router: Any

        if router_instance is not None:
            self.router = router_instance
            self._auto_strategy = self._discover_litellm_auto_strategy(router_instance)
            return

        model_list, fallbacks = build_litellm_model_list(config, include_auto_router=True)
        try:
            self.router = Router(
                model_list=model_list,
                fallbacks=fallbacks,
                num_retries=config.num_retries,
                timeout=config.timeout_seconds,
                cooldown_time=config.cooldown_time_seconds,
                routing_strategy=config.routing_strategy,
                fallback_on_unsupported_params=config.fallback_on_unsupported_params,
                set_verbose=False,
            )
        except Exception as exc:
            logger.warning(
                "LiteLLM Router init with auto_router/complexity_router failed (%s); "
                "reinitializing without auto_router entry.",
                exc,
            )
            basic_list, fallbacks = build_litellm_model_list(config, include_auto_router=False)
            self.router = Router(
                model_list=basic_list,
                fallbacks=fallbacks,
                num_retries=config.num_retries,
                timeout=config.timeout_seconds,
                cooldown_time=config.cooldown_time_seconds,
                routing_strategy=config.routing_strategy,
                fallback_on_unsupported_params=config.fallback_on_unsupported_params,
                set_verbose=False,
            )

        self._auto_strategy = self._discover_litellm_auto_strategy(self.router)
        if self.config.mode == "litellm_auto" and self._auto_strategy is None:
            logger.warning(
                "Routing mode is set to 'litellm_auto', but installed LiteLLM ComplexityRouter "
                "is unavailable; falling back to local scikit-learn 'classifier' mode."
            )

    @staticmethod
    def _discover_litellm_auto_strategy(router_obj: Any) -> Any:
        try:
            registry_fn = getattr(router_obj, "registry", None)
            if callable(registry_fn):
                plugins = registry_fn().plugins("complexity")
                entries = plugins.get("litellm-auto") if isinstance(plugins, Mapping) else None
                if entries:
                    strategy = getattr(entries[0], "strategy", None)
                    if strategy is not None and callable(getattr(strategy, "classify", None)):
                        return strategy
        except Exception as exc:
            logger.warning("Unable to inspect LiteLLM ComplexityRouter plugin: %s", exc)
        return None

    @property
    def supports_litellm_auto(self) -> bool:
        return self._auto_strategy is not None

    def select(
        self,
        tier: TierName,
        *,
        max_cost_tier: Optional[int | str] = None,
        force_model: Optional[str] = None,
    ) -> TierSelection:
        """Map difficulty tier + optional constraints/overrides to target LiteLLM alias & fallbacks."""
        effective_tier: TierName = tier
        constraint_applied = False
        constraint_reason: Optional[str] = None

        cap_rank = normalize_max_cost_tier(max_cost_tier)
        if cap_rank is not None and TIER_RANK[effective_tier] > cap_rank and not force_model:
            constrained_tier = RANK_TO_TIER[cap_rank]
            constraint_applied = True
            constraint_reason = (
                f"Clamped tier {effective_tier} -> {constrained_tier} due to max_cost_tier={max_cost_tier}."
            )
            effective_tier = constrained_tier

        tier_cfg = self.config.tiers[effective_tier]
        clean_force = force_model.strip() if isinstance(force_model, str) and force_model.strip() else None

        if clean_force is not None:
            # Resolve explicit `x-force-model` against aliases/keys/bare names if known.
            forced_alias = clean_force
            forced_primary = clean_force
            for t_cfg in self.config.tiers.values():
                if clean_force == t_cfg.alias:
                    forced_primary = t_cfg.primary
                    break
            else:
                _, resolved_key = _extract_provider_and_model(clean_force, self.config)
                forced_primary = resolved_key

            return TierSelection(
                tier=effective_tier,
                target_alias=forced_alias,
                primary_model=forced_primary,
                fallback_models=[],
                cost_tier=tier_cfg.cost_tier,
                forced_model=clean_force,
                constraint_applied=constraint_applied,
                constraint_reason=constraint_reason,
            )

        return TierSelection(
            tier=effective_tier,
            target_alias=tier_cfg.alias,
            primary_model=tier_cfg.primary,
            fallback_models=list(tier_cfg.fallbacks),
            cost_tier=tier_cfg.cost_tier,
            forced_model=None,
            constraint_applied=constraint_applied,
            constraint_reason=constraint_reason,
        )

    def classify_and_select(
        self,
        *,
        prompt: Optional[str] = None,
        messages: Optional[Sequence[Mapping[str, Any]]] = None,
        system_prompt: Optional[str] = None,
        force_model: Optional[str] = None,
        max_cost_tier: Optional[int | str] = None,
        mode_override: Optional[str] = None,
    ) -> RoutingDecisionSummary:
        """Analyze prompt complexity (or use litellm_auto) and select model alias & fallback chain."""
        configured_mode = (mode_override or self.config.mode).strip().lower()
        combined_text, _, _ = combine_prompt_and_messages(
            prompt, messages=messages, system_prompt=system_prompt
        )

        # Extract local structural features upfront for telemetry across both modes.
        features = extract_prompt_features(prompt, messages=messages, system_prompt=system_prompt)

        if configured_mode == "litellm_auto":
            if self._auto_strategy is not None:
                t0 = time.perf_counter()
                try:
                    raw_tier_enum, raw_score, signals = self._auto_strategy.classify(
                        combined_text, system_prompt
                    )
                    cls_latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                    raw_name = str(getattr(raw_tier_enum, "value", raw_tier_enum)).upper()
                    mapped_tier: TierName = (
                        "complex"
                        if raw_name in {"COMPLEX", "REASONING"}
                        else "medium"
                        if raw_name == "MEDIUM"
                        else "simple"
                    )
                    norm_score = round(min(1.0, max(0.0, float(raw_score))), 4)
                    confidence = round(min(0.99, max(0.55, abs(norm_score - 0.5) + 0.55)), 4)
                    escalated = False
                    escalation_reason = None
                    if confidence < self.config.confidence_threshold and mapped_tier != "complex":
                        prev = mapped_tier
                        mapped_tier = "medium" if prev == "simple" else "complex"
                        escalated = True
                        escalation_reason = (
                            f"LiteLLM AutoRouter confidence {confidence:.2f} < "
                            f"{self.config.confidence_threshold:.2f}; escalated {prev} -> {mapped_tier}"
                        )
                    reason = (
                        f"litellm_auto ComplexityRouter classified {raw_name} -> {mapped_tier} "
                        f"(signals={signals})"
                    )
                    if escalation_reason:
                        reason = f"{reason}; {escalation_reason}"
                    selection = self.select(
                        mapped_tier, max_cost_tier=max_cost_tier, force_model=force_model
                    )
                    if selection.forced_model:
                        reason = f"Forced via x-force-model='{selection.forced_model}'; {reason}"
                    elif selection.constraint_reason:
                        reason = f"{reason}; {selection.constraint_reason}"

                    return RoutingDecisionSummary(
                        tier=selection.tier,
                        score=norm_score,
                        confidence=confidence,
                        classifier_latency_ms=cls_latency_ms,
                        escalated=escalated,
                        escalation_reason=escalation_reason,
                        routing_mode_configured=configured_mode,
                        routing_mode_used="litellm_auto",
                        selection=selection,
                        reason=reason,
                        features=features,
                        classification=None,
                    )
                except Exception as exc:
                    logger.warning(
                        "LiteLLM ComplexityRouter failed during classify (%s); falling back to classifier.",
                        exc,
                    )
            else:
                logger.warning(
                    "litellm_auto mode unavailable on installed LiteLLM; falling back to classifier mode."
                )
            mode_used = "classifier_fallback"
        else:
            mode_used = "classifier"

        cls_res = self.classifier.predict(
            prompt,
            confidence_threshold=self.config.confidence_threshold,
            messages=messages,
            system_prompt=system_prompt,
        )
        selection = self.select(
            cls_res.tier, max_cost_tier=max_cost_tier, force_model=force_model
        )
        reason = cls_res.reason
        if selection.forced_model:
            reason = f"Forced via x-force-model='{selection.forced_model}' (predicted {cls_res.tier})"
        elif selection.constraint_reason:
            reason = f"{reason}; {selection.constraint_reason}"

        return RoutingDecisionSummary(
            tier=selection.tier,
            score=cls_res.score,
            confidence=cls_res.confidence,
            classifier_latency_ms=cls_res.latency_ms,
            escalated=cls_res.escalated,
            escalation_reason=cls_res.escalation_reason,
            routing_mode_configured=configured_mode,
            routing_mode_used=mode_used,
            selection=selection,
            reason=reason,
            features=cls_res.features,
            classification=cls_res,
        )

    async def _invoke_with_fallback(
        self,
        *,
        target_model: str,
        selection: TierSelection,
        msg_dicts: list[dict[str, Any]],
        call_kwargs: dict[str, Any],
    ) -> tuple[Any, bool]:
        """Call LiteLLM Router and ensure ordered fallback execution for both real and mocked routers."""
        is_native_litellm_router = (
            isinstance(self.router, Router)
            and getattr(type(self.router).acompletion, "__qualname__", "") == "Router.acompletion"
        )
        try:
            resp = await self.router.acompletion(
                model=target_model,
                messages=msg_dicts,
                **call_kwargs,
            )
            return resp, False
        except Exception as primary_exc:
            # Real unmocked litellm.Router already executes its own configured `fallbacks` when targeting
            # a known tier alias, UNLESS `x-force-model` / mocked handler bypassed Router fallback logic.
            if selection.forced_model or not selection.fallback_models:
                raise primary_exc
            if is_native_litellm_router and not isinstance(self.router.acompletion, type(None)):
                # Only try explicit fallback models if LiteLLM Router didn't already consume them
                # (e.g., if `router.acompletion` itself was monkeypatched on the instance).
                instance_overridden = "acompletion" in getattr(self.router, "__dict__", {})
                if not instance_overridden:
                    raise primary_exc

            last_err: Exception = primary_exc
            for fb_model in selection.fallback_models:
                try:
                    logger.warning(
                        "Primary target '%s' failed (%s); falling back to '%s'.",
                        target_model,
                        last_err,
                        fb_model,
                    )
                    fb_resp = await self.router.acompletion(
                        model=fb_model,
                        messages=msg_dicts,
                        **call_kwargs,
                    )
                    return fb_resp, True
                except Exception as fb_exc:
                    last_err = fb_exc
            raise last_err

    async def acompletion(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        prompt: Optional[str] = None,
        temperature: Optional[float] = 0.7,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        stream: bool = False,
        force_model: Optional[str] = None,
        max_cost_tier: Optional[int | str] = None,
        mode_override: Optional[str] = None,
        extra_kwargs: Optional[dict[str, Any]] = None,
    ) -> RoutedCompletionResult:
        """Classify complexity, select tier/model, invoke LiteLLM Router, and compute cost metrics."""
        t_start = time.perf_counter()
        msg_dicts = [dict(m) for m in messages]
        decision = self.classify_and_select(
            prompt=prompt,
            messages=msg_dicts,
            force_model=force_model,
            max_cost_tier=max_cost_tier,
            mode_override=mode_override,
        )
        selection = decision.selection
        target_model = selection.forced_model or selection.target_alias

        call_kwargs: dict[str, Any] = dict(extra_kwargs or {})
        if temperature is not None:
            call_kwargs["temperature"] = temperature
        if max_tokens is not None:
            call_kwargs["max_tokens"] = max_tokens
        if top_p is not None:
            call_kwargs["top_p"] = top_p
        if stream:
            call_kwargs["stream"] = True

        response, explicit_fallback = await self._invoke_with_fallback(
            target_model=target_model,
            selection=selection,
            msg_dicts=msg_dicts,
            call_kwargs=call_kwargs,
        )
        total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        if stream:
            return RoutedCompletionResult(
                decision=decision,
                response=response,
                routed_model=selection.primary_model,
                routed_provider=_extract_provider_and_model(selection.primary_model, self.config)[0],
                fallback_used=explicit_fallback,
                retry_count=0,
                prompt_tokens=int(decision.features.get("token_count") or 0),
                completion_tokens=0,
                total_tokens=int(decision.features.get("token_count") or 0),
                cost_usd=0.0,
                baseline_cost_usd=0.0,
                latency_ms=total_latency_ms,
                content="",
            )

        hidden = getattr(response, "_hidden_params", None) or {}
        additional_headers = hidden.get("additional_headers") or {}
        raw_executed = (
            hidden.get("litellm_model_name")
            or getattr(response, "model", None)
            or selection.primary_model
        )
        routed_provider, routed_model = _extract_provider_and_model(str(raw_executed), self.config)
        attempted_fallbacks = int(additional_headers.get("x-litellm-attempted-fallbacks") or 0)
        attempted_retries = int(additional_headers.get("x-litellm-attempted-retries") or 0)

        fallback_used = bool(
            explicit_fallback
            or attempted_fallbacks > 0
            or (
                not selection.forced_model
                and routed_model != selection.primary_model
                and routed_model in selection.fallback_models
            )
        )

        usage = getattr(response, "usage", None)
        if isinstance(usage, Mapping):
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        else:
            prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            total_tokens = int(
                getattr(usage, "total_tokens", prompt_tokens + completion_tokens)
                or (prompt_tokens + completion_tokens)
            )

        content = ""
        choices = getattr(response, "choices", None)
        if choices:
            first = choices[0]
            msg_obj = first.get("message") if isinstance(first, Mapping) else getattr(first, "message", None)
            if isinstance(msg_obj, Mapping):
                content = str(msg_obj.get("content") or "")
            elif msg_obj is not None:
                content = str(getattr(msg_obj, "content", "") or "")

        if prompt_tokens == 0 and decision.features.get("token_count"):
            prompt_tokens = int(decision.features["token_count"])
        if completion_tokens == 0 and content.strip():
            completion_tokens = max(1, len(content.strip()) // 4)
        total_tokens = max(total_tokens, prompt_tokens + completion_tokens)

        routed_pricing = self.config.resolve_pricing(routed_model)
        hidden_cost = hidden.get("response_cost")
        if hidden_cost is not None and float(hidden_cost) > 0.0:
            cost_usd = round(float(hidden_cost), 8)
        else:
            cost_usd = compute_token_cost_usd(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                pricing=routed_pricing,
                completion_response=response if routed_pricing.source.startswith("litellm") else None,
            )

        strongest_key = self.config.resolve_strongest_model_key()
        strongest_pricing = self.config.resolve_pricing(strongest_key)
        baseline_cost_usd = compute_token_cost_usd(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            pricing=strongest_pricing,
        )

        return RoutedCompletionResult(
            decision=decision,
            response=response,
            routed_model=routed_model,
            routed_provider=routed_provider,
            fallback_used=fallback_used,
            retry_count=attempted_retries,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost_usd=cost_usd,
            baseline_cost_usd=baseline_cost_usd,
            latency_ms=total_latency_ms,
            content=content,
        )
