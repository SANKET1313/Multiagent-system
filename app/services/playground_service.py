"""End-to-end Playground orchestration service: classify -> route -> LiteLLM execute -> track & log."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import hashlib
import logging
import os
import time
from typing import Any, Awaitable, Callable, Optional
import uuid

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm
from sqlalchemy.orm import Session

from app.infrastructure.database import DatabaseManager
from app.models.database_models import PromptExecutionLogRecord
from app.repositories.model_repository import ModelRepository
from app.repositories.playground_repository import PlaygroundLogRepository
from app.services.configuration_service import ConfigurationService
from classifier.prompt_complexity_classifier import (
    EmptyPromptError,
    PromptClassificationOutput,
    PromptComplexityClassifierEngine,
)
from router.intelligent_model_router import (
    IntelligentModelRouter,
    ModelSelectionResult,
    NoEligiblePlaygroundModelError,
    PlaygroundRoutingConfig,
    RegisteredModelInfo,
    load_registered_models_from_yaml,
    models_from_db_records,
)
from router.pricing import ModelPricingPer1M, compute_token_cost_usd

logger = logging.getLogger(__name__)

CompletionCallable = Callable[..., Awaitable[Any]]


class PlaygroundExecutionError(RuntimeError):
    """Raised when execution fails after exhausting eligible models/fallbacks."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        classification: Optional[dict[str, Any]] = None,
        selected_model: Optional[str] = None,
        provider: Optional[str] = None,
        routing_reason: str = "",
        fallback_used: bool = False,
        fallback_reason: Optional[str] = None,
        execution_time_ms: float = 0.0,
        log_id: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.classification = classification
        self.selected_model = selected_model
        self.provider = provider
        self.routing_reason = routing_reason
        self.fallback_used = fallback_used
        self.fallback_reason = fallback_reason
        self.execution_time_ms = execution_time_ms
        self.log_id = log_id


def _estimate_token_count(text: str) -> int:
    clean = (text or "").strip()
    if not clean:
        return 0
    return max(1, len(clean) // 4)


def _hash_prompt(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8", errors="ignore")).hexdigest()


def _classify_provider_error(exc: Exception) -> tuple[int, str]:
    msg = str(exc).lower()
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)) or "timeout" in msg or "timed out" in msg:
        return 504, f"provider_timeout: {exc}"
    if "context length" in msg or "maximum context" in msg or "too many tokens" in msg or "token limit" in msg:
        return 400, f"token_limit_exceeded: {exc}"
    if "402" in msg or "403" in msg or "payment" in msg or "credit" in msg or "insufficient_quota" in msg:
        return 402, f"provider_billing_or_auth_error: {exc}"
    if "429" in msg or "rate limit" in msg:
        return 429, f"provider_rate_limit: {exc}"
    if "401" in msg or "api key" in msg or "authentication" in msg:
        return 401, f"provider_authentication_error: {exc}"
    return 502, f"provider_error: {exc}"


def _extract_response_text(response: Any) -> str:
    if response is None:
        return ""
    if isinstance(response, dict):
        choices = response.get("choices") or []
        if choices:
            first = choices[0]
            msg = first.get("message") or {}
            if isinstance(msg, dict) and msg.get("content") is not None:
                return str(msg["content"])
            if first.get("text") is not None:
                return str(first["text"])
        return str(response.get("content") or "")

    choices = getattr(response, "choices", None)
    if choices:
        first = choices[0]
        msg = getattr(first, "message", None)
        if msg is not None and getattr(msg, "content", None) is not None:
            return str(msg.content)
        if getattr(first, "text", None) is not None:
            return str(first.text)
    if getattr(response, "content", None) is not None:
        return str(response.content)
    return ""


def _extract_token_usage(
    response: Any,
    *,
    fallback_input_tokens: int,
    response_text: str,
) -> tuple[int, int, str]:
    usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
    if usage is not None:
        if isinstance(usage, dict):
            in_toks = usage.get("prompt_tokens") or usage.get("input_tokens")
            out_toks = usage.get("completion_tokens") or usage.get("output_tokens")
        else:
            in_toks = getattr(usage, "prompt_tokens", None) or getattr(usage, "input_tokens", None)
            out_toks = getattr(usage, "completion_tokens", None) or getattr(usage, "output_tokens", None)
        if in_toks is not None or out_toks is not None:
            return (
                int(in_toks if in_toks is not None else fallback_input_tokens),
                int(out_toks if out_toks is not None else _estimate_token_count(response_text)),
                "actual_provider_usage",
            )
    return (
        fallback_input_tokens,
        _estimate_token_count(response_text),
        "estimated_character_fallback",
    )


class PlaygroundService:
    """Orchestrates Playground prompt classification, routing, execution, fallback, and cost analytics."""

    def __init__(
        self,
        *,
        config_service: ConfigurationService,
        db_manager: DatabaseManager,
        classifier: Optional[PromptComplexityClassifierEngine] = None,
        router: Optional[IntelligentModelRouter] = None,
        completion_fn: Optional[CompletionCallable] = None,
    ) -> None:
        self.config_service = config_service
        self.db_manager = db_manager
        self.classifier = classifier or PromptComplexityClassifierEngine()
        self._explicit_router = router
        self.completion_fn: CompletionCallable = completion_fn or litellm.acompletion

    def _build_router(self, catalog: list[RegisteredModelInfo]) -> IntelligentModelRouter:
        cfg: PlaygroundRoutingConfig = self.config_service.playground_routing_config
        if self._explicit_router is not None:
            self._explicit_router.config = cfg
            self._explicit_router._models = catalog
            return self._explicit_router
        return IntelligentModelRouter(config=cfg, models=catalog)

    def load_catalog(self, session: Optional[Session] = None) -> list[RegisteredModelInfo]:
        """Build unified model catalog from DB health state + config_service + YAML metadata."""
        yaml_models = load_registered_models_from_yaml(self.config_service.models_config_path)
        yaml_by_id = {m.full_id: m for m in yaml_models}

        catalog_by_id: dict[str, RegisteredModelInfo] = {}
        for cfg_m in self.config_service.models_config:
            full_id = f"{cfg_m.provider.value}/{cfg_m.model_name}"
            yaml_entry = yaml_by_id.get(full_id)
            catalog_by_id[full_id] = RegisteredModelInfo(
                provider=cfg_m.provider.value,
                model_name=cfg_m.model_name,
                display_name=cfg_m.display_name,
                tier=cfg_m.tier.value,
                capability_score=cfg_m.capability_score,
                input_cost_per_1k=cfg_m.input_cost_per_1k,
                output_cost_per_1k=cfg_m.output_cost_per_1k,
                avg_latency_ms=cfg_m.avg_latency_ms,
                max_context_tokens=cfg_m.max_context_tokens,
                supports_json=cfg_m.supports_json,
                supports_reasoning=cfg_m.supports_reasoning,
                supports_vision=yaml_entry.supports_vision if yaml_entry else False,
                supported_tasks=list(cfg_m.supported_tasks),
                enabled=cfg_m.enabled,
                healthy=True,
            )

        for full_id, yaml_entry in yaml_by_id.items():
            catalog_by_id.setdefault(full_id, yaml_entry)

        if session is not None:
            try:
                db_records = ModelRepository(session).list_all(enabled_only=False)
                for db_m in models_from_db_records(db_records):
                    existing = catalog_by_id.get(db_m.full_id)
                    if existing is not None:
                        existing.healthy = db_m.healthy
                        existing.enabled = db_m.enabled
                        existing.avg_latency_ms = db_m.avg_latency_ms
                        existing.capability_score = db_m.capability_score
                        existing.input_cost_per_1k = db_m.input_cost_per_1k
                        existing.output_cost_per_1k = db_m.output_cost_per_1k
                        existing.max_context_tokens = db_m.max_context_tokens
                        existing.supports_reasoning = db_m.supports_reasoning
                        existing.supports_json = db_m.supports_json
                    else:
                        catalog_by_id[db_m.full_id] = db_m
            except Exception as exc:
                logger.warning("Failed reading model registry from DB; using config catalog: %s", exc)

        return list(catalog_by_id.values())

    def get_models(self) -> list[dict[str, Any]]:
        with self.db_manager.session_scope() as session:
            catalog = self.load_catalog(session)
        return [m.to_api_dict() for m in catalog]

    def classify_prompt(
        self,
        *,
        prompt: str,
        context_messages: Optional[list[dict[str, Any]]] = None,
        system_prompt: str = "",
        use_llm_assist: bool = False,
        auto_routing: bool = True,
        manual_model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        require_vision: bool = False,
        preferred_provider: Optional[str] = None,
        max_cost_usd: Optional[float] = None,
    ) -> dict[str, Any]:
        """Classify a prompt and preview intelligent model routing without calling the generation LLM."""
        if not prompt or not prompt.strip():
            raise EmptyPromptError("Prompt must not be empty.")

        with self.db_manager.session_scope() as session:
            catalog = self.load_catalog(session)
        router = self._build_router(catalog)

        classification: Optional[PromptClassificationOutput] = None
        classification_failed = False
        classification_error: Optional[str] = None
        try:
            if use_llm_assist:
                self.classifier.enable_llm_assist = True
            classification = self.classifier.classify(
                prompt,
                messages=context_messages,
                system_prompt=system_prompt or None,
            )
        except EmptyPromptError:
            raise
        except Exception as exc:
            classification_failed = True
            classification_error = str(exc)
            logger.exception("Playground classification failed cleanly; falling back: %s", exc)

        est_in = _estimate_token_count(prompt)
        if context_messages:
            est_in += sum(_estimate_token_count(str(m.get("content", ""))) for m in context_messages)

        selection = router.select_model(
            classification=classification,
            estimated_input_tokens=est_in,
            max_tokens=max_tokens,
            auto_routing=auto_routing,
            manual_model=manual_model,
            require_vision=require_vision,
            preferred_provider=preferred_provider,
            max_cost_usd=max_cost_usd,
            classification_failed=classification_failed,
        )

        cls_dict = (
            classification.to_dict()
            if classification is not None
            else {
                "complexity": selection.complexity,
                "confidence": 0.0,
                "reason": (
                    f"Classification failed ({classification_error}); fell back to safe default routing."
                ),
                "factors": {},
                "probabilities": {},
                "method": "classification_error_safe_default",
                "latency_ms": 0.0,
                "fallback_used": True,
                "model_used": None,
                "description": "Classification fallback",
            }
        )

        return {
            "classification": cls_dict,
            "classification_failed": classification_failed,
            "selected_model": selection.selected_model,
            "model_name": selection.model_name,
            "provider": selection.provider,
            "display_name": selection.display_name,
            "estimated_input_tokens": selection.estimated_input_tokens,
            "estimated_output_tokens": selection.estimated_output_tokens,
            "estimated_cost": selection.estimated_cost_usd,
            "routing_reason": selection.routing_reason,
            "fallback_candidates": [m.full_id for m in selection.fallback_chain],
            "fallback_used": selection.fallback_used,
            "fallback_reason": selection.fallback_reason,
            "auto_routed": selection.auto_routed,
        }

    def _build_provider_kwargs(self, candidate: RegisteredModelInfo) -> dict[str, Any]:
        creds = self.config_service.get_provider_credentials()
        prov = candidate.provider.lower()
        kwargs: dict[str, Any] = {}
        if prov == "openai":
            cfg = creds.get("openai", {})
            if cfg.get("api_key") and not str(cfg["api_key"]).startswith("your-"):
                kwargs["api_key"] = cfg["api_key"]
            if cfg.get("base_url"):
                kwargs["api_base"] = cfg["base_url"]
        elif prov == "anthropic":
            cfg = creds.get("anthropic", {})
            if cfg.get("api_key") and not str(cfg["api_key"]).startswith("your-"):
                kwargs["api_key"] = cfg["api_key"]
            if cfg.get("base_url"):
                kwargs["api_base"] = cfg["base_url"]
        elif prov == "ollama":
            cfg = creds.get("ollama", {})
            if cfg.get("base_url"):
                kwargs["api_base"] = cfg["base_url"]
        return kwargs

    def _persist_execution_log(
        self,
        *,
        user_id: Optional[str],
        conversation_id: Optional[str],
        prompt: str,
        complexity_level: str,
        classification_confidence: float,
        selected_model: str,
        provider: str,
        input_tokens: int,
        output_tokens: int,
        estimated_cost: float,
        actual_cost: float,
        execution_time_ms: float,
        routing_reason: str,
        fallback_used: bool,
        fallback_reason: Optional[str],
        execution_status: str,
        classification_failed: bool,
        routing_failed: bool,
        classification_factors: dict[str, Any],
        error_message: Optional[str],
    ) -> tuple[str, Optional[str]]:
        """Persist `PromptExecutionLogRecord` while preventing DB outages from crashing caller flow."""
        log_id = str(uuid.uuid4())
        store_raw = bool(self.config_service.routing_config.privacy.store_raw_prompt)
        record = PromptExecutionLogRecord(
            id=log_id,
            user_id=user_id,
            conversation_id=conversation_id or str(uuid.uuid4()),
            prompt=prompt if store_raw else None,
            prompt_hash=_hash_prompt(prompt),
            prompt_length=len(prompt),
            complexity_level=complexity_level,
            classification_confidence=float(classification_confidence),
            selected_model=selected_model,
            provider=provider,
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            estimated_cost=float(estimated_cost),
            actual_cost=float(actual_cost),
            execution_time=float(execution_time_ms),
            routing_reason=routing_reason,
            fallback_used=bool(fallback_used),
            fallback_reason=fallback_reason,
            execution_status=execution_status,
            classification_failed=bool(classification_failed),
            routing_failed=bool(routing_failed),
            classification_factors=dict(classification_factors or {}),
            error_message=error_message,
        )
        try:
            with self.db_manager.session_scope() as session:
                PlaygroundLogRepository(session).create(record)
            return log_id, None
        except Exception as exc:
            logger.exception("Failed persisting PromptExecutionLogRecord (non-fatal): %s", exc)
            return log_id, f"Database logging warning: {exc}"

    async def execute_chat(
        self,
        *,
        prompt: str,
        messages: Optional[list[dict[str, Any]]] = None,
        system_prompt: str = "",
        auto_routing: bool = True,
        selected_model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        top_p: float = 0.25,
        search_enabled: bool = False,
        require_vision: bool = False,
        preferred_provider: Optional[str] = None,
        max_cost_usd: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
        user_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        use_llm_assist: bool = False,
    ) -> dict[str, Any]:
        """Classify prompt BEFORE execution, route to selected model, call LiteLLM with fallback, and log telemetry."""
        if not prompt or not prompt.strip():
            raise EmptyPromptError("Prompt must not be empty.")

        conv_id = conversation_id or str(uuid.uuid4())
        started = time.perf_counter()

        with self.db_manager.session_scope() as session:
            catalog = self.load_catalog(session)
        router = self._build_router(catalog)

        # Step 1: Classify BEFORE response generation
        classification: Optional[PromptClassificationOutput] = None
        classification_failed = False
        classification_error: Optional[str] = None
        try:
            if use_llm_assist:
                self.classifier.enable_llm_assist = True
            classification = self.classifier.classify(
                prompt,
                messages=messages,
                system_prompt=system_prompt or None,
            )
        except EmptyPromptError:
            raise
        except Exception as exc:
            classification_failed = True
            classification_error = str(exc)
            logger.exception("Prompt classification failed; falling back to safe default routing: %s", exc)

        # Build message list cleanly for LLM execution
        payload_messages: list[dict[str, Any]] = []
        effective_system = (system_prompt or "").strip()
        if search_enabled:
            hint = "Web search context requested by user: prioritize current, verifiable facts."
            effective_system = f"{effective_system}\n{hint}".strip() if effective_system else hint
        if effective_system:
            payload_messages.append({"role": "system", "content": effective_system})

        for msg in messages or []:
            role = str(msg.get("role", "")).strip()
            content = msg.get("content")
            if role in {"user", "assistant", "system"} and content is not None:
                payload_messages.append({"role": role, "content": str(content)})

        if not payload_messages or payload_messages[-1].get("role") != "user" or payload_messages[-1].get("content") != prompt:
            payload_messages.append({"role": "user", "content": prompt})

        estimated_input_tokens = sum(
            _estimate_token_count(str(m.get("content", ""))) for m in payload_messages
        )

        # Step 2: Intelligent Model Selection
        try:
            selection: ModelSelectionResult = router.select_model(
                classification=classification,
                estimated_input_tokens=estimated_input_tokens,
                max_tokens=max_tokens,
                auto_routing=auto_routing,
                manual_model=selected_model,
                require_vision=require_vision,
                preferred_provider=preferred_provider,
                max_cost_usd=max_cost_usd,
                classification_failed=classification_failed,
            )
        except NoEligiblePlaygroundModelError as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
            cls_dict = (
                classification.to_dict()
                if classification is not None
                else {
                    "complexity": "MEDIUM",
                    "confidence": 0.0,
                    "reason": f"Classification failed ({classification_error}).",
                    "factors": {},
                    "method": "classification_error_safe_default",
                    "latency_ms": 0.0,
                }
            )
            log_id, _ = self._persist_execution_log(
                user_id=user_id,
                conversation_id=conv_id,
                prompt=prompt,
                complexity_level=cls_dict["complexity"],
                classification_confidence=float(cls_dict.get("confidence", 0.0)),
                selected_model=selected_model or "none",
                provider="none",
                input_tokens=estimated_input_tokens,
                output_tokens=0,
                estimated_cost=0.0,
                actual_cost=0.0,
                execution_time_ms=elapsed_ms,
                routing_reason=str(exc),
                fallback_used=False,
                fallback_reason="routing_no_eligible_model",
                execution_status="failed",
                classification_failed=classification_failed,
                routing_failed=True,
                classification_factors=cls_dict.get("factors", {}),
                error_message=str(exc),
            )
            raise PlaygroundExecutionError(
                str(exc),
                status_code=503,
                classification=cls_dict,
                selected_model=selected_model or "none",
                provider="none",
                routing_reason=str(exc),
                execution_time_ms=elapsed_ms,
                log_id=log_id,
            ) from exc

        cls_dict = (
            classification.to_dict()
            if classification is not None
            else {
                "complexity": selection.complexity,
                "confidence": 0.0,
                "reason": (
                    f"Classification failed ({classification_error}); routed via safe default "
                    f"'{selection.selected_model}'."
                ),
                "factors": {},
                "probabilities": {},
                "method": "classification_error_safe_default",
                "latency_ms": 0.0,
                "fallback_used": True,
                "model_used": None,
                "description": "Classification fallback",
            }
        )

        # Step 3: Execute via LiteLLM using the SELECTED model (+ ordered fallbacks on failure)
        candidates = [selection.selected_entry, *selection.fallback_chain]
        effective_timeout = float(timeout_seconds or self.config_service.playground_routing_config.timeout_seconds)

        attempt_errors: list[str] = []
        last_status_code = 502
        response_obj: Any = None
        executed_entry: Optional[RegisteredModelInfo] = None

        for idx, candidate in enumerate(candidates):
            safe_max_tokens = max(
                16,
                min(int(max_tokens), max(16, candidate.max_context_tokens - estimated_input_tokens)),
            )
            call_kwargs: dict[str, Any] = {
                "model": candidate.litellm_model,
                "messages": payload_messages,
                "temperature": float(temperature),
                "max_tokens": safe_max_tokens,
                "top_p": float(top_p),
                "timeout": effective_timeout,
                **self._build_provider_kwargs(candidate),
            }
            try:
                response_obj = await asyncio.wait_for(
                    self.completion_fn(**call_kwargs),
                    timeout=effective_timeout + 1.0,
                )
                executed_entry = candidate
                break
            except Exception as exc:
                err_code, tagged = _classify_provider_error(exc)
                last_status_code = err_code
                attempt_errors.append(f"{candidate.full_id} -> {tagged}")
                logger.warning(
                    "Playground LLM attempt %d/%d failed on %s: %s",
                    idx + 1,
                    len(candidates),
                    candidate.full_id,
                    tagged,
                )

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)

        # Do NOT silently report success when all LLM attempts fail
        if executed_entry is None or response_obj is None:
            combined_error = " | ".join(attempt_errors) or "All eligible LLM candidates failed."
            log_id, _ = self._persist_execution_log(
                user_id=user_id,
                conversation_id=conv_id,
                prompt=prompt,
                complexity_level=selection.complexity,
                classification_confidence=float(cls_dict.get("confidence", 0.0)),
                selected_model=selection.selected_model,
                provider=selection.provider,
                input_tokens=estimated_input_tokens,
                output_tokens=0,
                estimated_cost=selection.estimated_cost_usd,
                actual_cost=0.0,
                execution_time_ms=elapsed_ms,
                routing_reason=selection.routing_reason,
                fallback_used=bool(selection.fallback_used or len(attempt_errors) > 1),
                fallback_reason=combined_error,
                execution_status="failed",
                classification_failed=classification_failed,
                routing_failed=False,
                classification_factors=cls_dict.get("factors", {}),
                error_message=combined_error,
            )
            raise PlaygroundExecutionError(
                combined_error,
                status_code=last_status_code,
                classification=cls_dict,
                selected_model=selection.selected_model,
                provider=selection.provider,
                routing_reason=selection.routing_reason,
                fallback_used=bool(selection.fallback_used or len(attempt_errors) > 1),
                fallback_reason=combined_error,
                execution_time_ms=elapsed_ms,
                log_id=log_id,
            )

        runtime_fallback_used = executed_entry.full_id != selection.selected_model
        fallback_used = bool(selection.fallback_used or runtime_fallback_used)

        reason_parts: list[str] = []
        if selection.fallback_reason:
            reason_parts.append(selection.fallback_reason)
        if attempt_errors:
            reason_parts.append("; ".join(attempt_errors))
        fallback_reason = " | ".join(reason_parts) if reason_parts else None

        routing_reason = selection.routing_reason
        if runtime_fallback_used:
            routing_reason = (
                f"{selection.routing_reason} Runtime fallback switched to "
                f"'{executed_entry.full_id}' after primary error."
            )

        response_text = _extract_response_text(response_obj)
        actual_in_toks, actual_out_toks, cost_method = _extract_token_usage(
            response_obj,
            fallback_input_tokens=estimated_input_tokens,
            response_text=response_text,
        )

        pricing = ModelPricingPer1M(
            model=executed_entry.litellm_model,
            input_cost_per_1m_usd=round(executed_entry.input_cost_per_1k * 1000.0, 6),
            output_cost_per_1m_usd=round(executed_entry.output_cost_per_1k * 1000.0, 6),
            source="registry_and_litellm",
        )
        actual_cost_usd = compute_token_cost_usd(
            prompt_tokens=actual_in_toks,
            completion_tokens=actual_out_toks,
            pricing=pricing,
            completion_response=response_obj,
        )
        execution_status = "fallback_completed" if fallback_used else "completed"

        log_id, db_warning = self._persist_execution_log(
            user_id=user_id,
            conversation_id=conv_id,
            prompt=prompt,
            complexity_level=selection.complexity,
            classification_confidence=float(cls_dict.get("confidence", 0.0)),
            selected_model=executed_entry.full_id,
            provider=executed_entry.provider,
            input_tokens=actual_in_toks,
            output_tokens=actual_out_toks,
            estimated_cost=selection.estimated_cost_usd,
            actual_cost=actual_cost_usd,
            execution_time_ms=elapsed_ms,
            routing_reason=routing_reason,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            execution_status=execution_status,
            classification_failed=classification_failed,
            routing_failed=False,
            classification_factors=cls_dict.get("factors", {}),
            error_message=None,
        )

        return {
            "id": log_id,
            "conversation_id": conv_id,
            "response": response_text,
            "classification": cls_dict,
            "complexity_level": selection.complexity,
            "classification_confidence": float(cls_dict.get("confidence", 0.0)),
            "classification_failed": classification_failed,
            "selected_model": executed_entry.full_id,
            "model_name": executed_entry.model_name,
            "display_name": executed_entry.display_name,
            "provider": executed_entry.provider,
            "requested_primary_model": selection.selected_model,
            "auto_routed": selection.auto_routed,
            "input_tokens": actual_in_toks,
            "output_tokens": actual_out_toks,
            "total_tokens": actual_in_toks + actual_out_toks,
            "estimated_cost": selection.estimated_cost_usd,
            "actual_cost": actual_cost_usd,
            "cost_calculation_method": cost_method,
            "execution_time_ms": elapsed_ms,
            "routing_reason": routing_reason,
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason,
            "execution_status": execution_status,
            "warnings": [db_warning] if db_warning else [],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
