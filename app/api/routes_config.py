"""Routing configuration and classifier management API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.dependencies import AppContainer, get_container, get_db_session, require_admin_auth
from app.models.schemas import ClassifierStatusResponse, RetrainResponse, RoutingConfigSchema
from app.repositories.event_repository import EventRepository

router = APIRouter(prefix="/api/v1", tags=["Configuration & Classifier"])


@router.get("/config/routing", response_model=RoutingConfigSchema)
def get_routing_config(container: AppContainer = Depends(get_container)) -> RoutingConfigSchema:
    """Return active routing, optimization, verification, and privacy configuration."""
    return container.config_service.routing_config


@router.put(
    "/config/routing",
    response_model=RoutingConfigSchema,
    dependencies=[Depends(require_admin_auth)],
)
def update_routing_config(
    payload: RoutingConfigSchema,
    persist: bool = Query(default=True),
    container: AppContainer = Depends(get_container),
) -> RoutingConfigSchema:
    """Update routing configuration (admin protected)."""
    return container.config_service.update_routing_config(payload, persist=persist)


@router.get("/classifier/status", response_model=ClassifierStatusResponse)
def get_classifier_status(container: AppContainer = Depends(get_container)) -> ClassifierStatusResponse:
    """Inspect active prompt complexity classifier status and benchmark metrics."""
    status_data = container.classifier.get_status()
    return ClassifierStatusResponse(**{k: v for k, v in status_data.items() if k != "load_error"})


@router.post(
    "/classifier/retrain",
    response_model=RetrainResponse,
    dependencies=[Depends(require_admin_auth)],
)
def retrain_classifier(
    force_promote: bool = Query(default=False),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
) -> RetrainResponse:
    """Retrain the prompt complexity classifier using base data + approved feedback (admin protected)."""
    event_repo = EventRepository(session)
    return container.learning_agent.retrain_classifier(event_repo, force_promote=force_promote)
