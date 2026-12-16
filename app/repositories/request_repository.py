"""Repository for request records (pure persistence, no business logic)."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import desc, select
from sqlalchemy.orm import Session, selectinload

from app.models.database_models import RequestRecord


class RequestRepository:
    """Data access layer for RequestRecord."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, record: RequestRecord) -> RequestRecord:
        self.session.add(record)
        self.session.flush()
        return record

    def get_by_id(self, request_id: str, include_relations: bool = True) -> Optional[RequestRecord]:
        stmt = select(RequestRecord).where(RequestRecord.id == request_id)
        if include_relations:
            stmt = stmt.options(
                selectinload(RequestRecord.verification_results),
                selectinload(RequestRecord.agent_traces),
                selectinload(RequestRecord.routing_events),
                selectinload(RequestRecord.learning_feedback),
            )
        return self.session.execute(stmt).scalar_one_or_none()

    def update(self, record: RequestRecord) -> RequestRecord:
        self.session.add(record)
        self.session.flush()
        return record

    def list_requests(
        self,
        *,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        complexity: Optional[str] = None,
        status: Optional[str] = None,
        verification_status: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[RequestRecord]:
        stmt = select(RequestRecord)
        if start_date is not None:
            stmt = stmt.where(RequestRecord.created_at >= start_date)
        if end_date is not None:
            stmt = stmt.where(RequestRecord.created_at <= end_date)
        if provider:
            stmt = stmt.where(RequestRecord.selected_provider == provider)
        if model:
            stmt = stmt.where(RequestRecord.selected_model == model)
        if complexity:
            stmt = stmt.where(RequestRecord.complexity == complexity)
        if status:
            stmt = stmt.where(RequestRecord.status == status)
        if verification_status:
            stmt = stmt.where(RequestRecord.verification_status == verification_status)

        stmt = stmt.order_by(desc(RequestRecord.created_at)).limit(limit).offset(offset)
        return list(self.session.execute(stmt).scalars().all())
