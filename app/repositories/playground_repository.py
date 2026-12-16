"""Repository for playground prompt execution telemetry logs."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.models.database_models import PromptExecutionLogRecord


class PlaygroundLogRepository:
    """Data access layer for PromptExecutionLogRecord."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, record: PromptExecutionLogRecord) -> PromptExecutionLogRecord:
        self.session.add(record)
        self.session.flush()
        return record

    def list_logs(
        self,
        *,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        complexity_level: Optional[str] = None,
        provider: Optional[str] = None,
        selected_model: Optional[str] = None,
        execution_status: Optional[str] = None,
        conversation_id: Optional[str] = None,
        user_id: Optional[str] = None,
        limit: int = 500,
        offset: int = 0,
    ) -> list[PromptExecutionLogRecord]:
        stmt = select(PromptExecutionLogRecord)
        if start_date is not None:
            stmt = stmt.where(PromptExecutionLogRecord.created_at >= start_date)
        if end_date is not None:
            stmt = stmt.where(PromptExecutionLogRecord.created_at <= end_date)
        if complexity_level:
            stmt = stmt.where(PromptExecutionLogRecord.complexity_level == complexity_level.upper())
        if provider:
            stmt = stmt.where(PromptExecutionLogRecord.provider == provider.lower())
        if selected_model:
            stmt = stmt.where(PromptExecutionLogRecord.selected_model == selected_model)
        if execution_status:
            stmt = stmt.where(PromptExecutionLogRecord.execution_status == execution_status)
        if conversation_id:
            stmt = stmt.where(PromptExecutionLogRecord.conversation_id == conversation_id)
        if user_id:
            stmt = stmt.where(PromptExecutionLogRecord.user_id == user_id)

        stmt = stmt.order_by(desc(PromptExecutionLogRecord.created_at)).limit(limit).offset(offset)
        return list(self.session.execute(stmt).scalars().all())

    def count_logs(self) -> int:
        stmt = select(func.count()).select_from(PromptExecutionLogRecord)
        return int(self.session.execute(stmt).scalar_one() or 0)
