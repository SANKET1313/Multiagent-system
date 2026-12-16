"""Operational metrics API endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.dependencies import get_db_session
from app.repositories.event_repository import EventRepository
from app.repositories.request_repository import RequestRepository
from app.services.metrics_service import MetricsService

router = APIRouter(prefix="/api/v1/metrics", tags=["Metrics"])


def _build_service(session: Session) -> MetricsService:
    return MetricsService(RequestRepository(session), EventRepository(session))


@router.get("/summary")
def get_metrics_summary(
    start_date: Optional[datetime] = Query(default=None),
    end_date: Optional[datetime] = Query(default=None),
    provider: Optional[str] = Query(default=None),
    model: Optional[str] = Query(default=None),
    complexity: Optional[str] = Query(default=None),
    request_status: Optional[str] = Query(default=None, alias="status"),
    verification_status: Optional[str] = Query(default=None),
    session: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Return high-level operational KPIs, latency percentiles, and distributions."""
    return _build_service(session).get_summary(
        start_date=start_date,
        end_date=end_date,
        provider=provider,
        model=model,
        complexity=complexity,
        status=request_status,
        verification_status=verification_status,
    )


@router.get("/costs")
def get_cost_metrics(
    start_date: Optional[datetime] = Query(default=None),
    end_date: Optional[datetime] = Query(default=None),
    provider: Optional[str] = Query(default=None),
    model: Optional[str] = Query(default=None),
    complexity: Optional[str] = Query(default=None),
    request_status: Optional[str] = Query(default=None, alias="status"),
    verification_status: Optional[str] = Query(default=None),
    session: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Return cost breakdown by provider, model, complexity, and baseline savings."""
    return _build_service(session).get_cost_metrics(
        start_date=start_date,
        end_date=end_date,
        provider=provider,
        model=model,
        complexity=complexity,
        status=request_status,
        verification_status=verification_status,
    )


@router.get("/quality")
def get_quality_metrics(
    start_date: Optional[datetime] = Query(default=None),
    end_date: Optional[datetime] = Query(default=None),
    provider: Optional[str] = Query(default=None),
    model: Optional[str] = Query(default=None),
    complexity: Optional[str] = Query(default=None),
    request_status: Optional[str] = Query(default=None, alias="status"),
    verification_status: Optional[str] = Query(default=None),
    session: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Return verification pass rates, quality scores, and failure reasons."""
    return _build_service(session).get_quality_metrics(
        start_date=start_date,
        end_date=end_date,
        provider=provider,
        model=model,
        complexity=complexity,
        status=request_status,
        verification_status=verification_status,
    )


@router.get("/escalations")
def get_escalation_metrics(
    start_date: Optional[datetime] = Query(default=None),
    end_date: Optional[datetime] = Query(default=None),
    provider: Optional[str] = Query(default=None),
    model: Optional[str] = Query(default=None),
    complexity: Optional[str] = Query(default=None),
    request_status: Optional[str] = Query(default=None, alias="status"),
    verification_status: Optional[str] = Query(default=None),
    session: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Return escalation, fallback, and provider error analytics."""
    return _build_service(session).get_escalation_metrics(
        start_date=start_date,
        end_date=end_date,
        provider=provider,
        model=model,
        complexity=complexity,
        status=request_status,
        verification_status=verification_status,
    )


@router.get("/complexity-routing")
def get_complexity_routing_metrics(
    start_date: Optional[datetime] = Query(default=None),
    end_date: Optional[datetime] = Query(default=None),
    provider: Optional[str] = Query(default=None),
    model: Optional[str] = Query(default=None),
    complexity: Optional[str] = Query(default=None),
    request_status: Optional[str] = Query(default=None, alias="status"),
    verification_status: Optional[str] = Query(default=None),
    session: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Return complexity tier distribution, savings vs baseline, and confidence histograms."""
    return _build_service(session).get_complexity_routing_metrics(
        start_date=start_date,
        end_date=end_date,
        provider=provider,
        model=model,
        complexity=complexity,
        status=request_status,
        verification_status=verification_status,
    )
