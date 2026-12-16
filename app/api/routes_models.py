"""Model registry API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.api.dependencies import get_db_session, require_admin_auth
from app.models.schemas import ModelCreateRequest, ModelResponse
from app.repositories.model_repository import ModelRepository
from app.services.model_registry import ModelRegistryService

router = APIRouter(prefix="/api/v1", tags=["Models"])


@router.get("/models", response_model=list[ModelResponse])
def list_models(
    enabled_only: bool = Query(default=False),
    session: Session = Depends(get_db_session),
) -> list[ModelResponse]:
    """List registered LLM models and their capability, pricing, and health metadata."""
    service = ModelRegistryService(ModelRepository(session))
    records = service.list_models(enabled_only=enabled_only)
    return [ModelResponse.model_validate(r) for r in records]


@router.post(
    "/models",
    response_model=ModelResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_admin_auth)],
)
def register_model(
    payload: ModelCreateRequest,
    session: Session = Depends(get_db_session),
) -> ModelResponse:
    """Register or update a model in the registry (admin protected)."""
    service = ModelRegistryService(ModelRepository(session))
    record = service.register_model(payload)
    return ModelResponse.model_validate(record)
