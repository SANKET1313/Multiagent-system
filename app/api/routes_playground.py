"""FastAPI routes for Prompt Complexity Classifier & Intelligent Model Routing Playground."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.dependencies import AppContainer, get_container, get_db_session, require_admin_auth
from app.repositories.event_repository import EventRepository
from app.repositories.request_repository import RequestRepository
from app.repositories.verification_repository import VerificationRepository
from app.services.metrics_service import MetricsService
from app.services.playground_service import PlaygroundExecutionError, PlaygroundService
from classifier.prompt_complexity_classifier import EmptyPromptError
from router.intelligent_model_router import NoEligiblePlaygroundModelError, PlaygroundRoutingConfig

router = APIRouter(prefix="/api/playground", tags=["playground"])


class PlaygroundMessageItem(BaseModel):
    role: str = Field(..., description="Conversation role: system, user, or assistant")
    content: Any = Field(default="")


class PlaygroundChatRequest(BaseModel):
    prompt: str = Field(..., description="User prompt to classify, route, and execute")
    messages: list[PlaygroundMessageItem] = Field(default_factory=list)
    system_prompt: str = Field(default="")
    auto_routing: bool = Field(default=True)
    selected_model: Optional[str] = Field(default=None)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=16, le=65536)
    top_p: float = Field(default=0.25, ge=0.0, le=1.0)
    search_enabled: bool = Field(default=False)
    require_vision: bool = Field(default=False)
    preferred_provider: Optional[str] = Field(default=None)
    max_cost_usd: Optional[float] = Field(default=None, ge=0.0)
    timeout_seconds: Optional[float] = Field(default=None, gt=0.0, le=300.0)
    user_id: Optional[str] = Field(default=None)
    conversation_id: Optional[str] = Field(default=None)
    use_llm_assist: bool = Field(default=False)


class PlaygroundClassifyRequest(BaseModel):
    prompt: str = Field(..., description="User prompt to analyze without calling response LLM")
    messages: list[PlaygroundMessageItem] = Field(default_factory=list)
    auto_routing: bool = Field(default=True)
    manual_model: Optional[str] = Field(default=None)
    max_tokens: Optional[int] = Field(default=None, ge=16, le=65536)
    require_vision: bool = Field(default=False)
    preferred_provider: Optional[str] = Field(default=None)
    max_cost_usd: Optional[float] = Field(default=None, ge=0.0)
    use_llm_assist: bool = Field(default=False)


def _get_playground_service(container: AppContainer) -> PlaygroundService:
    svc = getattr(container, "playground_service", None)
    if svc is not None:
        return svc
    svc = PlaygroundService(
        config_service=container.config_service,
        db_manager=container.db_manager,
    )
    container.playground_service = svc
    return svc


@router.post("/chat")
async def playground_chat(
    payload: PlaygroundChatRequest,
    container: AppContainer = Depends(get_container),
) -> Any:
    """Classify prompt, select optimal model (when Auto Routing enabled), execute LLM, and log telemetry."""
    service = _get_playground_service(container)
    history = [{"role": m.role, "content": m.content} for m in payload.messages]
    try:
        return await service.execute_chat(
            prompt=payload.prompt,
            messages=history,
            system_prompt=payload.system_prompt,
            auto_routing=payload.auto_routing,
            selected_model=payload.selected_model,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            top_p=payload.top_p,
            search_enabled=payload.search_enabled,
            require_vision=payload.require_vision,
            preferred_provider=payload.preferred_provider,
            max_cost_usd=payload.max_cost_usd,
            timeout_seconds=payload.timeout_seconds,
            user_id=payload.user_id,
            conversation_id=payload.conversation_id,
            use_llm_assist=payload.use_llm_assist,
        )
    except EmptyPromptError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error_code": "empty_prompt", "message": str(exc)},
        ) from exc
    except PlaygroundExecutionError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "detail": exc.message,
                "error_code": "playground_execution_failed",
                "execution_status": "failed",
                "classification": exc.classification,
                "selected_model": exc.selected_model,
                "provider": exc.provider,
                "routing_reason": exc.routing_reason,
                "fallback_used": exc.fallback_used,
                "fallback_reason": exc.fallback_reason,
                "execution_time_ms": exc.execution_time_ms,
                "log_id": exc.log_id,
            },
        )


@router.post("/classify")
def playground_classify(
    payload: PlaygroundClassifyRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Classify prompt complexity and preview model routing without executing an LLM call."""
    service = _get_playground_service(container)
    history = [{"role": m.role, "content": m.content} for m in payload.messages]
    try:
        return service.classify_prompt(
            prompt=payload.prompt,
            context_messages=history,
            use_llm_assist=payload.use_llm_assist,
            auto_routing=payload.auto_routing,
            manual_model=payload.manual_model,
            max_tokens=payload.max_tokens,
            require_vision=payload.require_vision,
            preferred_provider=payload.preferred_provider,
            max_cost_usd=payload.max_cost_usd,
        )
    except EmptyPromptError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error_code": "empty_prompt", "message": str(exc)},
        ) from exc
    except NoEligiblePlaygroundModelError as exc:
        raise HTTPException(
            status_code=503,
            detail={"error_code": "no_eligible_model", "message": str(exc)},
        ) from exc


@router.get("/models")
def list_playground_models(
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Return available registered models, pricing, context limits, and supported capabilities."""
    service = _get_playground_service(container)
    models = service.get_models()
    return {"models": models, "count": len(models)}


@router.get("/routing-config")
def get_playground_routing_config(
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Return active 4-tier Playground intelligent routing configuration."""
    return container.config_service.playground_routing_config.model_dump(mode="json")


@router.put("/routing-config", dependencies=[Depends(require_admin_auth)])
def update_playground_routing_config(
    payload: PlaygroundRoutingConfig,
    persist: bool = Query(default=True),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Update Playground intelligent routing configuration (admin protected)."""
    updated = container.config_service.update_playground_routing_config(payload, persist=persist)
    return updated.model_dump(mode="json")


@router.get("/analytics")
def get_playground_analytics(
    complexity_level: Optional[str] = Query(default=None),
    provider: Optional[str] = Query(default=None),
    selected_model: Optional[str] = Query(default=None),
    limit: int = Query(default=500, ge=1, le=5000),
    session: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Return aggregated complexity, model, provider, token, cost, latency, and fallback analytics."""
    metrics_service = MetricsService(
        request_repo=RequestRepository(session),
        event_repo=EventRepository(session),
        verification_repo=VerificationRepository(session),
    )
    return metrics_service.get_playground_analytics(
        complexity_level=complexity_level,
        provider=provider,
        selected_model=selected_model,
        limit=limit,
    )
