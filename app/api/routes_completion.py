"""Completion, request inspection, and feedback API endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Query, status
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.api.dependencies import AppContainer, get_container, get_db_session
from app.models.enums import RequestStatus
from app.models.schemas import (
    CompletionRequest,
    CompletionResponse,
    FeedbackCreateRequest,
    PromptFeatures,
    RequestDetailResponse,
    StandardErrorResponse,
)
from app.repositories.event_repository import EventRepository
from app.repositories.request_repository import RequestRepository

router = APIRouter(prefix="/api/v1", tags=["Completions & Requests"])


@router.post(
    "/completions",
    response_model=CompletionResponse,
    responses={
        422: {"model": StandardErrorResponse, "description": "No eligible model satisfied constraints"},
        502: {"model": StandardErrorResponse, "description": "All upstream providers failed"},
    },
)
async def create_completion(
    payload: CompletionRequest,
    background_tasks: BackgroundTasks,
    container: AppContainer = Depends(get_container),
    x_correlation_id: Optional[str] = Header(default=None, alias="X-Correlation-ID"),
) -> CompletionResponse | JSONResponse:
    """Route and execute a completion request through the multi-agent pipeline."""
    result = await container.coordinator.handle_completion(
        payload,
        correlation_id=x_correlation_id,
        background_tasks=background_tasks,
    )
    if result.status == RequestStatus.FAILED:
        http_status = (
            422
            if result.error_code == "no_eligible_model"
            else status.HTTP_502_BAD_GATEWAY
        )
        error_payload = StandardErrorResponse(
            request_id=result.request_id,
            correlation_id=result.correlation_id,
            status="failed",
            error_code=result.error_code or "completion_failed",
            message=result.error_message or "Completion request failed.",
            retryable=result.retryable,
            provider=result.provider,
        )
        return JSONResponse(status_code=http_status, content=error_payload.model_dump(mode="json"))
    return result


@router.get("/requests/{request_id}", response_model=RequestDetailResponse)
def get_request_detail(
    request_id: str,
    session: Session = Depends(get_db_session),
) -> RequestDetailResponse:
    """Fetch complete audit trail, routing events, traces, and verification results for a request."""
    repo = RequestRepository(session)
    record = repo.get_by_id(request_id, include_relations=True)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Request '{request_id}' not found.",
        )
    return RequestDetailResponse.model_validate(record)


@router.get("/requests", response_model=list[RequestDetailResponse])
def list_requests(
    start_date: Optional[datetime] = Query(default=None),
    end_date: Optional[datetime] = Query(default=None),
    provider: Optional[str] = Query(default=None),
    model: Optional[str] = Query(default=None),
    complexity: Optional[str] = Query(default=None),
    request_status: Optional[str] = Query(default=None, alias="status"),
    verification_status: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_db_session),
) -> list[RequestDetailResponse]:
    """List recent requests with optional filters."""
    repo = RequestRepository(session)
    rows = repo.list_requests(
        start_date=start_date,
        end_date=end_date,
        provider=provider,
        model=model,
        complexity=complexity,
        status=request_status,
        verification_status=verification_status,
        limit=limit,
        offset=offset,
    )
    return [RequestDetailResponse.model_validate(row) for row in rows]


@router.post("/requests/{request_id}/feedback", status_code=status.HTTP_201_CREATED)
def submit_feedback(
    request_id: str,
    payload: FeedbackCreateRequest,
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
) -> dict[str, object]:
    """Submit a human review complexity correction for a logged request."""
    req_repo = RequestRepository(session)
    event_repo = EventRepository(session)
    record = req_repo.get_by_id(request_id, include_relations=False)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Request '{request_id}' not found.",
        )

    existing_features = (
        record.learning_feedback[0].features_json
        if getattr(record, "learning_feedback", None)
        else None
    )
    features = (
        PromptFeatures.model_validate(existing_features)
        if existing_features
        else PromptFeatures(
            estimated_token_count=max(1, record.input_tokens or 10),
            char_count=max(1, (record.input_tokens or 10) * 4),
            word_count=max(1, record.input_tokens or 8),
            sentence_count=1,
            line_count=1,
            instruction_indicator_count=1,
            constraint_count=0,
            has_context=False,
            requires_structured_output=False,
            requires_json=False,
            reasoning_indicator_count=0,
            code_indicator_count=0,
            input_message_count=1,
            task_type=record.task_type,
            avg_word_length=5.0,
            question_count=0,
        )
    )

    fb = container.learning_agent.capture_signal(
        event_repo=event_repo,
        request_id=record.id,
        prompt_hash=record.prompt_hash,
        features=features,
        original_complexity=record.complexity,
        verification_failed=(record.verification_status == "failed"),
        escalation_occurred=record.escalated,
        corrected_label=payload.corrected_label.value,
        review_status=payload.review_status.value,
        notes=payload.notes,
    )
    return {"id": fb.id, "request_id": fb.request_id, "review_status": fb.review_status}
