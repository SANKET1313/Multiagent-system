"""Repository for quality verification results."""

from __future__ import annotations

from typing import Optional

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.models.database_models import VerificationResultRecord


class VerificationRepository:
    """Data access layer for VerificationResultRecord."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def add(self, result: VerificationResultRecord) -> VerificationResultRecord:
        self.session.add(result)
        self.session.flush()
        return result

    def list_by_request_id(self, request_id: str) -> list[VerificationResultRecord]:
        stmt = (
            select(VerificationResultRecord)
            .where(VerificationResultRecord.request_id == request_id)
            .order_by(VerificationResultRecord.created_at.asc())
        )
        return list(self.session.execute(stmt).scalars().all())

    def list_recent(self, limit: int = 500) -> list[VerificationResultRecord]:
        stmt = (
            select(VerificationResultRecord)
            .order_by(desc(VerificationResultRecord.created_at))
            .limit(limit)
        )
        return list(self.session.execute(stmt).scalars().all())

    def get_latest_for_request(self, request_id: str) -> Optional[VerificationResultRecord]:
        stmt = (
            select(VerificationResultRecord)
            .where(VerificationResultRecord.request_id == request_id)
            .order_by(desc(VerificationResultRecord.created_at))
            .limit(1)
        )
        return self.session.execute(stmt).scalar_one_or_none()
