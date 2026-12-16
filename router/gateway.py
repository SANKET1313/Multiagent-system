"""OpenAI-compatible `/v1/chat/completions` gateway powered by LiteLLM TierRouter."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, AsyncIterator, Optional
import uuid

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.api.dependencies import AppContainer, get_container
from app.infrastructure.logging import correlation_id_ctx, get_logger, log_event, request_id_ctx
from app.repositories.event_repository import EventRepository
from app.repositories.request_repository import RequestRepository
from app.services.audit_service import AuditService
from classifier.features import combine_prompt_and_messages
from router.litellm_router import TierRouter, normalize_max_cost_tier

logger = get_logger("autopilot.gateway")
v1_router = APIRouter(tags=["OpenAI-Compatible Gateway"])


class ChatMessageInput(BaseModel):
    role: str = Field(min_length=1, max_length=32)
    content: str = Field(default="")


class ChatCompletionGatewayRequest(BaseModel):
    model: str = Field(default="auto")
    messages: list[ChatMessageInput] = Field(min_length=1)
    temperature: Optional[float] = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    stream: bool = False
    max_cost_tier: Optional[int | str] = None
    routing_mode: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RoutingPreviewRequest(BaseModel):
    prompt: str = Field(min_length=1)
    system_prompt: Optional[str] = None
    max_cost_tier: Optional[int | str] = None
    force_model: Optional[str] = None
    routing_mode: Optional[str] = None


def _should_log_prompts(container: AppContainer) -> bool:
    env_flag = os.getenv("LOG_PROMPTS")
    if env_flag is not None:
        return env_flag.strip().lower() in {"1", "true", "yes", "on"}
    return bool(
        container.config_service.routing_config.privacy.log_raw_prompt
        or container.config_service.settings.log_prompts
    )


def _require_tier_router(container: AppContainer) -> TierRouter:
    if container.tier_router is None:
        raise HTTPException(
            status_code=503,
            detail="LiteLLM TierRouter is not initialized (missing litellm_routing configuration).",
        )
    return container.tier_router


@v1_router.get("/v1/routing/info")
def get_routing_info(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    """Return active declarative LiteLLM routing config and resolved per-1M token pricing."""
    tier_router = _require_tier_router(container)
    cfg = tier_router.config
    models_out: dict[str, Any] = {}
    for key, m_def in cfg.models.items():
        pricing = cfg.resolve_pricing(key)
        models_out[key] = {
            "provider": m_def.provider,
            "litellm_model": m_def.litellm_model,
            "input_cost_per_1m_usd": pricing.input_cost_per_1m_usd,
            "output_cost_per_1m_usd": pricing.output_cost_per_1m_usd,
            "pricing_source": pricing.source,
        }
    return {
        "mode": cfg.mode,
        "confidence_threshold": cfg.confidence_threshold,
        "litellm_auto_supported": tier_router.supports_litellm_auto,
        "strongest_model": cfg.resolve_strongest_model_key(),
        "tiers": {
            name: {
                "alias": t.alias,
                "cost_tier": t.cost_tier,
                "primary": t.primary,
                "fallbacks": t.fallbacks,
            }
            for name, t in cfg.tiers.items()
        },
        "models": models_out,
    }


@v1_router.post("/v1/routing/preview")
def preview_routing_decision(
    body: RoutingPreviewRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Preview complexity classification and routed model without calling downstream providers."""
    tier_router = _require_tier_router(container)
    try:
        normalize_max_cost_tier(body.max_cost_tier)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    decision = tier_router.classify_and_select(
        prompt=body.prompt,
        system_prompt=body.system_prompt,
        force_model=body.force_model,
        max_cost_tier=body.max_cost_tier,
        mode_override=body.routing_mode,
    )
    selected_pricing = tier_router.config.resolve_pricing(decision.selection.primary_model)
    strongest_pricing = tier_router.config.resolve_pricing(
        tier_router.config.resolve_strongest_model_key()
    )
    return {
        "tier": decision.tier,
        "score": decision.score,
        "confidence": decision.confidence,
        "escalated": decision.escalated,
        "escalation_reason": decision.escalation_reason,
        "classifier_latency_ms": decision.classifier_latency_ms,
        "routing_mode_configured": decision.routing_mode_configured,
        "routing_mode_used": decision.routing_mode_used,
        "target_alias": decision.selection.target_alias,
        "chosen_model": decision.selection.primary_model,
        "fallback_models": decision.selection.fallback_models,
        "constraint_applied": decision.selection.constraint_applied,
        "reason": decision.reason,
        "features": decision.features,
        "selected_model_pricing_per_1m": {
            "input": selected_pricing.input_cost_per_1m_usd,
            "output": selected_pricing.output_cost_per_1m_usd,
            "source": selected_pricing.source,
        },
        "baseline_model_pricing_per_1m": {
            "model": tier_router.config.resolve_strongest_model_key(),
            "input": strongest_pricing.input_cost_per_1m_usd,
            "output": strongest_pricing.output_cost_per_1m_usd,
            "source": strongest_pricing.source,
        },
    }


@v1_router.post("/v1/chat/completions")
async def chat_completions(
    payload: ChatCompletionGatewayRequest,
    request: Request,
    response: Response,
    x_force_model: Optional[str] = Header(default=None, alias="x-force-model"),
    x_max_cost_tier: Optional[str] = Header(default=None, alias="x-max-cost-tier"),
    x_correlation_id: Optional[str] = Header(default=None, alias="X-Correlation-ID"),
    container: AppContainer = Depends(get_container),
) -> Any:
    """OpenAI-compatible chat completions endpoint backed by ComplexityClassifier + LiteLLM Router."""
    tier_router = _require_tier_router(container)
    request_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    correlation_id = x_correlation_id or request.headers.get("x-correlation-id") or str(uuid.uuid4())
    request_id_ctx.set(request_id)
    correlation_id_ctx.set(correlation_id)

    effective_max_cost_tier = (
        payload.max_cost_tier if payload.max_cost_tier is not None else x_max_cost_tier
    )
    try:
        normalize_max_cost_tier(effective_max_cost_tier)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    force_model = x_force_model or (
        None if payload.model in {"", "auto", "litellm-auto"} else payload.model
    )
    msg_dicts = [m.model_dump() for m in payload.messages]
    prompt_text, _, _ = combine_prompt_and_messages(messages=msg_dicts)
    prompt_hash = AuditService.hash_prompt(prompt_text)
    log_prompts = _should_log_prompts(container)
    store_raw = bool(container.config_service.routing_config.privacy.store_raw_prompt)

    privacy_payload: dict[str, Any] = {
        "prompt_hash": prompt_hash,
        "prompt_length": len(prompt_text),
    }
    if log_prompts:
        privacy_payload["prompt_preview"] = prompt_text[:300]
    log_event(logger, logging.INFO, "gateway_chat_request_received", **privacy_payload)

    try:
        result = await tier_router.acompletion(
            messages=msg_dicts,
            prompt=prompt_text,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            top_p=payload.top_p,
            stream=payload.stream,
            force_model=force_model,
            max_cost_tier=effective_max_cost_tier,
            mode_override=payload.routing_mode,
        )
    except Exception as exc:
        preview = tier_router.classify_and_select(
            prompt=prompt_text,
            messages=msg_dicts,
            force_model=force_model,
            max_cost_tier=effective_max_cost_tier,
            mode_override=payload.routing_mode,
        )
        with container.db_manager.session_scope() as session:
            AuditService.record_litellm_request(
                RequestRepository(session),
                EventRepository(session),
                request_id=request_id,
                correlation_id=correlation_id,
                prompt_text=prompt_text,
                tier=preview.tier,
                complexity_score=preview.score,
                confidence=preview.confidence,
                routed_model=preview.selection.primary_model,
                routed_provider=preview.selection.primary_model.split("/", 1)[0],
                routing_mode=preview.routing_mode_used,
                fallback_used=False,
                escalated=preview.escalated,
                prompt_tokens=int(preview.features.get("token_count") or 0),
                completion_tokens=0,
                cost_usd=0.0,
                baseline_cost_usd=0.0,
                latency_ms=preview.classifier_latency_ms,
                selection_reason=preview.reason,
                store_raw_prompt=store_raw,
                status="failed",
                error_code="provider_execution_failed",
                error_message=str(exc),
            )
        log_event(
            logger,
            logging.ERROR,
            "gateway_chat_request_failed",
            tier=preview.tier,
            routed_model=preview.selection.primary_model,
            prompt_hash=prompt_hash,
            prompt_length=len(prompt_text),
            error=str(exc),
        )
        raise HTTPException(
            status_code=502,
            detail=f"All routed deployments failed for tier '{preview.tier}': {exc}",
        ) from exc

    headers = {
        "x-routed-model": result.routed_model,
        "x-complexity-tier": result.decision.tier,
        "x-routing-mode": result.decision.routing_mode_used,
        "x-fallback-used": str(result.fallback_used).lower(),
        "x-classifier-confidence": f"{result.decision.confidence:.4f}",
        "x-correlation-id": correlation_id,
    }

    if payload.stream:
        async def _sse_stream() -> AsyncIterator[str]:
            t0 = time.perf_counter()
            chunks_text: list[str] = []
            try:
                async for chunk in result.response:
                    chunk_dict = (
                        chunk.model_dump()
                        if hasattr(chunk, "model_dump")
                        else dict(chunk)
                        if isinstance(chunk, dict)
                        else {"choices": []}
                    )
                    for ch in chunk_dict.get("choices") or []:
                        delta = ch.get("delta") or {}
                        if isinstance(delta, dict) and delta.get("content"):
                            chunks_text.append(str(delta["content"]))
                    yield f"data: {json.dumps(chunk_dict)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                full_content = "".join(chunks_text)
                stream_latency_ms = round(result.latency_ms + (time.perf_counter() - t0) * 1000.0, 2)
                p_toks = result.prompt_tokens
                c_toks = max(1, len(full_content) // 4) if full_content.strip() else 0
                from router.pricing import compute_token_cost_usd

                p_rate = tier_router.config.resolve_pricing(result.routed_model)
                s_rate = tier_router.config.resolve_pricing(
                    tier_router.config.resolve_strongest_model_key()
                )
                c_usd = compute_token_cost_usd(
                    prompt_tokens=p_toks, completion_tokens=c_toks, pricing=p_rate
                )
                b_usd = compute_token_cost_usd(
                    prompt_tokens=p_toks, completion_tokens=c_toks, pricing=s_rate
                )
                with container.db_manager.session_scope() as session:
                    AuditService.record_litellm_request(
                        RequestRepository(session),
                        EventRepository(session),
                        request_id=request_id,
                        correlation_id=correlation_id,
                        prompt_text=prompt_text,
                        tier=result.decision.tier,
                        complexity_score=result.decision.score,
                        confidence=result.decision.confidence,
                        routed_model=result.routed_model,
                        routed_provider=result.routed_provider,
                        routing_mode=result.decision.routing_mode_used,
                        fallback_used=result.fallback_used,
                        escalated=result.decision.escalated,
                        prompt_tokens=p_toks,
                        completion_tokens=c_toks,
                        cost_usd=c_usd,
                        baseline_cost_usd=b_usd,
                        latency_ms=stream_latency_ms,
                        selection_reason=result.decision.reason,
                        fallback_model=(
                            result.decision.selection.fallback_models[0]
                            if result.decision.selection.fallback_models
                            else None
                        ),
                        store_raw_prompt=store_raw,
                        status="completed",
                        response_content=full_content,
                    )

        return StreamingResponse(_sse_stream(), media_type="text/event-stream", headers=headers)

    with container.db_manager.session_scope() as session:
        AuditService.record_litellm_request(
            RequestRepository(session),
            EventRepository(session),
            request_id=request_id,
            correlation_id=correlation_id,
            prompt_text=prompt_text,
            tier=result.decision.tier,
            complexity_score=result.decision.score,
            confidence=result.decision.confidence,
            routed_model=result.routed_model,
            routed_provider=result.routed_provider,
            routing_mode=result.decision.routing_mode_used,
            fallback_used=result.fallback_used,
            escalated=result.decision.escalated,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            cost_usd=result.cost_usd,
            baseline_cost_usd=result.baseline_cost_usd,
            latency_ms=result.latency_ms,
            selection_reason=result.decision.reason,
            fallback_model=(
                result.decision.selection.fallback_models[0]
                if result.decision.selection.fallback_models
                else None
            ),
            store_raw_prompt=store_raw,
            status="completed",
            response_content=result.content,
        )

    log_event(
        logger,
        logging.INFO,
        "gateway_chat_request_completed",
        tier=result.decision.tier,
        routed_model=result.routed_model,
        fallback_used=result.fallback_used,
        confidence=result.decision.confidence,
        cost_usd=result.cost_usd,
        baseline_cost_usd=result.baseline_cost_usd,
        latency_ms=result.latency_ms,
        prompt_hash=prompt_hash,
        prompt_length=len(prompt_text),
    )

    body = {
        "id": request_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": result.routed_model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result.content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.total_tokens,
        },
        "routing": {
            "tier": result.decision.tier,
            "complexity_score": result.decision.score,
            "confidence": result.decision.confidence,
            "routed_model": result.routed_model,
            "fallback_used": result.fallback_used,
            "escalated": result.decision.escalated,
            "routing_mode": result.decision.routing_mode_used,
            "cost_usd": result.cost_usd,
            "baseline_cost_usd": result.baseline_cost_usd,
            "latency_ms": result.latency_ms,
            "reason": result.decision.reason,
        },
    }
    return JSONResponse(content=body, headers=headers)
