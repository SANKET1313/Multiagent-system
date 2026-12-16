"""Repository for traces, routing events, verification results, and learning feedback."""

from __future__ import annotations

from typing import Optional

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.models.database_models import (
    AgentTraceRecord,
    LearningFeedbackRecord,
    RoutingEventRecord,
    VerificationResultRecord,
)


class EventRepository:
    """Data access layer for audit, trace, verification, and learning events."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def add_trace(self, trace: AgentTraceRecord) -> AgentTraceRecord:
        self.session.add(trace)
        self.session.flush()
        return trace

    def add_traces(self, traces: list[AgentTraceRecord]) -> None:
        self.session.add_all(traces)
        self.session.flush()

    def add_routing_event(self, event: RoutingEventRecord) -> RoutingEventRecord:
        self.session.add(event)
        self.session.flush()
        return event

    def add_verification_result(self, result: VerificationResultRecord) -> VerificationResultRecord:
        self.session.add(result)
        self.session.flush()
        return result

    def add_learning_feedback(self, feedback: LearningFeedbackRecord) -> LearningFeedbackRecord:
        self.session.add(feedback)
        self.session.flush()
        return feedback

    def list_routing_events(self, request_id: Optional[str] = None, limit: int = 200) -> list[RoutingEventRecord]:
        stmt = select(RoutingEventRecord)
        if request_id:
            stmt = stmt.where(RoutingEventRecord.request_id == request_id)
        stmt = stmt.order_by(desc(RoutingEventRecord.created_at)).limit(limit)
        return list(self.session.execute(stmt).scalars().all())

    def list_verification_results(self, limit: int = 500) -> list[VerificationResultRecord]:
        stmt = select(VerificationResultRecord).order_by(desc(VerificationResultRecord.created_at)).limit(limit)
        return list(self.session.execute(stmt).scalars().all())

    def list_trainable_feedback(self) -> list[LearningFeedbackRecord]:
        stmt = select(LearningFeedbackRecord).where(
            LearningFeedbackRecord.corrected_label.is_not(None),
            LearningFeedbackRecord.review_status == "approved",
        )
        return list(self.session.execute(stmt).scalars().all())

    def mark_feedback_used(self, feedback_ids: list[int], version: str) -> None:
        if not feedback_ids:
            return
        stmt = select(LearningFeedbackRecord).where(LearningFeedbackRecord.id.in_(feedback_ids))
        for item in self.session.execute(stmt).scalars().all():
            item.used_for_training = True
            item.training_version = version
        self.session.flush()
