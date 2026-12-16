"""Audit, prompt-hashing, and persistence coordination service."""

from __future__ import annotations

import hashlib
from typing import Any, Optional

from app.infrastructure.tracing import TraceSpan
from app.models.database_models import (
    AgentTraceRecord,
    LearningFeedbackRecord,
    RequestRecord,
    RoutingEventRecord,
    VerificationResultRecord,
)
from app.models.schemas import (
    ClassificationResult,
    PromptFeatures,
    RoutingDecision,
    VerificationResultSchema,
)
from app.repositories.event_repository import EventRepository
from app.repositories.request_repository import RequestRepository
from app.repositories.verification_repository import VerificationRepository


class AuditService:
    """Handles privacy-preserving prompt hashing and structured audit record persistence."""

    @staticmethod
    def hash_prompt(text: str, algorithm: str = "sha256") -> str:
        hasher = hashlib.new(algorithm)
        hasher.update(text.encode("utf-8"))
        return hasher.hexdigest()

    @staticmethod
    def create_request_record(
        request_repo: RequestRepository,
        *,
        request_id: str,
        correlation_id: str,
        prompt_text: str,
        task_type: str,
        classification: ClassificationResult,
        store_raw_prompt: bool,
        hash_algorithm: str = "sha256",
    ) -> RequestRecord:
        cls_tier = (
            "medium"
            if classification.complexity.value == "moderate"
            else classification.complexity.value
        )
        record = RequestRecord(
            id=request_id,
            correlation_id=correlation_id,
            prompt_hash=AuditService.hash_prompt(prompt_text, hash_algorithm),
            raw_prompt=prompt_text if store_raw_prompt else None,
            prompt_length=len(prompt_text),
            task_type=task_type,
            complexity=classification.complexity.value,
            tier=cls_tier,
            complexity_confidence=classification.confidence,
            confidence=classification.confidence,
            classifier_used=classification.classifier_used,
            classifier_fallback_used=classification.fallback_used,
            classifier_fallback_reason=classification.fallback_reason,
            classifier_escalated=False,
            status="pending",
            verification_status="pending",
        )
        return request_repo.create(record)

    @staticmethod
    def record_litellm_request(
        request_repo: RequestRepository,
        event_repo: EventRepository,
        *,
        request_id: str,
        correlation_id: str,
        prompt_text: str,
        tier: str,
        complexity_score: float,
        confidence: float,
        routed_model: str,
        routed_provider: str,
        routing_mode: str,
        fallback_used: bool,
        escalated: bool,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        baseline_cost_usd: float,
        latency_ms: float,
        selection_reason: str,
        candidate_models: Optional[list[dict[str, Any]]] = None,
        fallback_model: Optional[str] = None,
        store_raw_prompt: bool = False,
        status: str = "completed",
        response_content: Optional[str] = None,
        error_code: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> RequestRecord:
        """Persist a LiteLLM-routed `/v1/chat/completions` request and its routing event."""
        legacy_complexity = "moderate" if tier == "medium" else tier
        total_tokens = max(0, prompt_tokens) + max(0, completion_tokens)
        record = RequestRecord(
            id=request_id,
            correlation_id=correlation_id,
            prompt_hash=AuditService.hash_prompt(prompt_text),
            raw_prompt=prompt_text if store_raw_prompt else None,
            prompt_length=len(prompt_text),
            task_type="chat",
            complexity=legacy_complexity,
            tier=tier,
            complexity_score=round(float(complexity_score), 4),
            complexity_confidence=round(float(confidence), 4),
            confidence=round(float(confidence), 4),
            classifier_used=routing_mode,
            classifier_fallback_used=(routing_mode == "classifier_fallback"),
            classifier_fallback_reason=selection_reason if routing_mode == "classifier_fallback" else None,
            classifier_escalated=escalated,
            selected_provider=routed_provider,
            selected_model=routed_model,
            routed_model=routed_model,
            routing_mode=routing_mode,
            fallback_used=fallback_used,
            fallback_count=1 if fallback_used else 0,
            input_tokens=prompt_tokens,
            output_tokens=completion_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=cost_usd,
            actual_cost_usd=cost_usd,
            cost_usd=cost_usd,
            baseline_highest_tier_cost_usd=baseline_cost_usd,
            baseline_cost_usd=baseline_cost_usd,
            cost_calculation_method="litellm_pricing",
            pricing_status="known",
            latency_ms=latency_ms,
            status=status,
            error_code=error_code,
            error_message=error_message,
            response_content=response_content,
            verification_status="skipped",
            escalated=escalated,
            escalation_count=1 if escalated else 0,
        )
        created = request_repo.create(record)
        event = RoutingEventRecord(
            request_id=request_id,
            selected_provider=routed_provider,
            selected_model=routed_model,
            fallback_model=fallback_model,
            candidate_models=candidate_models or [],
            estimated_cost_usd=cost_usd,
            expected_latency_ms=latency_ms,
            routing_score=complexity_score,
            selection_reason=selection_reason,
            attempt_number=2 if fallback_used else 1,
            is_fallback=fallback_used,
            is_escalation=escalated,
        )
        event_repo.add_routing_event(event)
        return created

    @staticmethod
    def record_routing_event(
        event_repo: EventRepository,
        *,
        request_id: str,
        decision: RoutingDecision,
        attempt_number: int = 1,
        is_fallback: bool = False,
        is_escalation: bool = False,
    ) -> RoutingEventRecord:
        event = RoutingEventRecord(
            request_id=request_id,
            selected_provider=decision.selected_provider,
            selected_model=decision.selected_model,
            fallback_model=decision.fallback_model,
            candidate_models=[c.model_dump() for c in decision.candidate_models],
            estimated_cost_usd=decision.estimated_cost_usd,
            expected_latency_ms=decision.expected_latency_ms,
            routing_score=decision.routing_score,
            selection_reason=decision.selection_reason,
            budget_filtered_count=decision.budget_filtered_count,
            latency_filtered_count=decision.latency_filtered_count,
            attempt_number=attempt_number,
            is_fallback=is_fallback,
            is_escalation=is_escalation,
        )
        return event_repo.add_routing_event(event)

    @staticmethod
    def record_traces(
        event_repo: EventRepository,
        *,
        request_id: str,
        correlation_id: str,
        spans: list[TraceSpan],
    ) -> None:
        records = [
            AgentTraceRecord(
                request_id=request_id,
                correlation_id=correlation_id,
                agent_name=span.agent_name,
                step_order=span.step_order,
                status=span.status,
                duration_ms=span.duration_ms,
                input_summary=span.input_summary,
                output_summary=span.output_summary,
                error_message=span.error_message,
            )
            for span in spans
        ]
        if records:
            event_repo.add_traces(records)

    @staticmethod
    def record_verification(
        repo: VerificationRepository | EventRepository,
        *,
        request_id: str,
        verification: VerificationResultSchema,
        escalation_triggered: bool = False,
    ) -> VerificationResultRecord:
        rec = VerificationResultRecord(
            request_id=request_id,
            passed=verification.passed,
            quality_score=verification.quality_score,
            checks_run=verification.checks_run,
            failure_reasons=verification.failure_reasons,
            escalation_recommended=verification.escalation_recommended,
            escalation_triggered=escalation_triggered,
            escalation_reason=verification.escalation_reason,
            judge_used=verification.judge_used,
            judge_score=verification.judge_score,
            duration_ms=verification.duration_ms,
        )
        if isinstance(repo, VerificationRepository):
            return repo.add(rec)
        return repo.add_verification_result(rec)

    @staticmethod
    def record_learning_feedback(
        event_repo: EventRepository,
        *,
        request_id: str,
        prompt_hash: str,
        features: PromptFeatures,
        original_complexity: str,
        corrected_label: Optional[str] = None,
        verification_failed: bool = False,
        escalation_occurred: bool = False,
        review_status: str = "pending",
        notes: Optional[str] = None,
    ) -> LearningFeedbackRecord:
        rec = LearningFeedbackRecord(
            request_id=request_id,
            prompt_hash=prompt_hash,
            features_json=features.model_dump(),
            original_complexity=original_complexity,
            corrected_label=corrected_label,
            verification_failed=verification_failed,
            escalation_occurred=escalation_occurred,
            review_status=review_status,
            used_for_training=False,
            notes=notes,
        )
        return event_repo.add_learning_feedback(rec)
