"""Model registry service managing model metadata and provider health sync."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from app.models.database_models import ModelRegistryRecord
from app.models.schemas import ModelConfigEntry, ModelCreateRequest
from app.repositories.model_repository import ModelRepository


class ModelRegistryService:
    """Business logic around model registry persistence and health status."""

    def __init__(self, repository: ModelRepository) -> None:
        self.repository = repository

    def sync_from_config(self, entries: list[ModelConfigEntry]) -> list[ModelRegistryRecord]:
        synced: list[ModelRegistryRecord] = []
        for entry in entries:
            record = ModelRegistryRecord(
                provider=entry.provider.value,
                model_name=entry.model_name,
                display_name=entry.display_name,
                tier=entry.tier.value,
                capability_score=entry.capability_score,
                input_cost_per_1k=entry.input_cost_per_1k,
                output_cost_per_1k=entry.output_cost_per_1k,
                avg_latency_ms=entry.avg_latency_ms,
                max_context_tokens=entry.max_context_tokens,
                supports_json=entry.supports_json,
                supports_reasoning=entry.supports_reasoning,
                supported_tasks=list(entry.supported_tasks),
                enabled=entry.enabled,
                healthy=True,
                is_highest_tier=entry.is_highest_tier,
            )
            synced.append(self.repository.upsert(record))
        return synced

    def list_models(self, *, enabled_only: bool = False) -> list[ModelRegistryRecord]:
        return self.repository.list_all(enabled_only=enabled_only)

    def get_model(self, provider: str, model_name: str) -> Optional[ModelRegistryRecord]:
        return self.repository.get_by_provider_and_name(provider, model_name)

    def register_model(self, payload: ModelCreateRequest) -> ModelRegistryRecord:
        record = ModelRegistryRecord(
            provider=payload.provider.value,
            model_name=payload.model_name,
            display_name=payload.display_name,
            tier=payload.tier.value,
            capability_score=payload.capability_score,
            input_cost_per_1k=payload.input_cost_per_1k,
            output_cost_per_1k=payload.output_cost_per_1k,
            avg_latency_ms=payload.avg_latency_ms,
            max_context_tokens=payload.max_context_tokens,
            supports_json=payload.supports_json,
            supports_reasoning=payload.supports_reasoning,
            supported_tasks=list(payload.supported_tasks),
            enabled=payload.enabled,
            healthy=True,
            is_highest_tier=payload.is_highest_tier,
        )
        return self.repository.upsert(record)

    def set_provider_health(self, provider: str, healthy: bool) -> int:
        return self.repository.update_health(provider, healthy, datetime.now(timezone.utc))

    def record_observed_latency(self, provider: str, model_name: str, observed_latency_ms: float) -> None:
        """Update exponential moving average latency for future routing decisions."""
        rec = self.repository.get_by_provider_and_name(provider, model_name)
        if rec is None or observed_latency_ms <= 0:
            return
        alpha = 0.25
        updated = round((1.0 - alpha) * rec.avg_latency_ms + alpha * observed_latency_ms, 2)
        self.repository.update_avg_latency(provider, model_name, updated)
