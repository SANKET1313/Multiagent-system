"""Repository for model registry persistence."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.database_models import ModelRegistryRecord


class ModelRepository:
    """Data access layer for ModelRegistryRecord."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def list_all(self, *, enabled_only: bool = False) -> list[ModelRegistryRecord]:
        stmt = select(ModelRegistryRecord)
        if enabled_only:
            stmt = stmt.where(ModelRegistryRecord.enabled.is_(True))
        stmt = stmt.order_by(ModelRegistryRecord.capability_score.asc())
        return list(self.session.execute(stmt).scalars().all())

    def get_by_provider_and_name(self, provider: str, model_name: str) -> Optional[ModelRegistryRecord]:
        stmt = select(ModelRegistryRecord).where(
            ModelRegistryRecord.provider == provider,
            ModelRegistryRecord.model_name == model_name,
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def upsert(self, record: ModelRegistryRecord) -> ModelRegistryRecord:
        existing = self.get_by_provider_and_name(record.provider, record.model_name)
        if existing is None:
            self.session.add(record)
            self.session.flush()
            return record

        existing.display_name = record.display_name
        existing.tier = record.tier
        existing.capability_score = record.capability_score
        existing.input_cost_per_1k = record.input_cost_per_1k
        existing.output_cost_per_1k = record.output_cost_per_1k
        existing.avg_latency_ms = record.avg_latency_ms
        existing.max_context_tokens = record.max_context_tokens
        existing.supports_json = record.supports_json
        existing.supports_reasoning = record.supports_reasoning
        existing.supported_tasks = record.supported_tasks
        existing.enabled = record.enabled
        existing.is_highest_tier = record.is_highest_tier
        self.session.flush()
        return existing

    def update_health(
        self,
        provider: str,
        healthy: bool,
        checked_at: datetime,
    ) -> int:
        stmt = select(ModelRegistryRecord).where(ModelRegistryRecord.provider == provider)
        records = list(self.session.execute(stmt).scalars().all())
        for rec in records:
            rec.healthy = healthy
            rec.last_health_check = checked_at
        self.session.flush()
        return len(records)

    def update_avg_latency(self, provider: str, model_name: str, new_avg_latency_ms: float) -> None:
        rec = self.get_by_provider_and_name(provider, model_name)
        if rec is not None:
            rec.avg_latency_ms = new_avg_latency_ms
            self.session.flush()
