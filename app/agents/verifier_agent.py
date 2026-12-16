"""Verifier agent: performs async/sync quality checks and bounded escalation."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Optional

from app.agents.execution_agent import ExecutionAgent
from app.agents.learning_agent import LearningAgent
from app.agents.observability_agent import ObservabilityAgent
from app.agents.routing_agent import RoutingAgent
from app.ai.quality_evaluator import JudgeCallable, QualityEvaluator
from app.ai.routing_optimizer import NoEligibleModelError
from app.infrastructure.database import DatabaseManager
from app.infrastructure.logging import get_logger, log_event
from app.infrastructure.tracing import TraceSpan
from app.models.enums import RequestStatus, VerificationStatus
from app.models.schemas import (
    CompletionRequest,
    PromptFeatures,
    RoutingConfigSchema,
    VerificationResultSchema,
)
from app.repositories.event_repository import EventRepository
from app.repositories.model_repository import ModelRepository
from app.repositories.request_repository import RequestRepository
from app.repositories.verification_repository import VerificationRepository
from app.services.audit_service import AuditService
from app.services.cost_calculator import CostCalculator
from app.services.model_registry import ModelRegistryService

logger = get_logger(__name__)


@dataclass
class VerificationOutcome:
    verification: VerificationResultSchema
    escalated: bool
    escalation_provider: Optional[str] = None
    escalation_model: Optional[str] = None
    escalated_content: Optional[str] = None
    additional_input_tokens: int = 0
    additional_output_tokens: int = 0
    additional_cost_usd: float = 0.0
    additional_latency_ms: float = 0.0


class VerifierAgent:
    """Verifies response quality and triggers bounded escalation when quality fails.

    TODO: Replace in-process FastAPI BackgroundTasks with a durable external worker
    queue (e.g., Redis + ARQ/Celery) for guaranteed verification delivery across restarts.
    """

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        quality_evaluator: QualityEvaluator,
        routing_agent: RoutingAgent,
        execution_agent: ExecutionAgent,
        learning_agent: LearningAgent,
        judge_fn: Optional[JudgeCallable] = None,
    ) -> None:
        self.db_manager = db_manager
        self.quality_evaluator = quality_evaluator
        self.routing_agent = routing_agent
        self.execution_agent = execution_agent
        self.learning_agent = learning_agent
        self.judge_fn = judge_fn

    async def verify_and_maybe_escalate(
        self,
        *,
        request_id: str,
        correlation_id: str,
        request: CompletionRequest,
        features: PromptFeatures,
        original_complexity: str,
        response_content: str,
        current_provider: str,
        current_model: str,
        routing_config: RoutingConfigSchema,
    ) -> VerificationOutcome:
        span = TraceSpan(
            agent_name="verifier_agent",
            step_order=4,
            input_summary={
                "provider": current_provider,
                "model": current_model,
                "task_type": request.task_type.value,
            },
        )

        verification = await self.quality_evaluator.evaluate(
            content=response_content,
            task_type=request.task_type.value,
            require_json=request.require_json,
            required_fields=request.required_fields,
            routing_config=routing_config,
            prompt_summary=f"task={request.task_type.value},tokens={features.estimated_token_count}",
            judge_fn=self.judge_fn,
        )

        escalated = False
        esc_provider: Optional[str] = None
        esc_model: Optional[str] = None
        esc_content: Optional[str] = None
        add_in_tok = 0
        add_out_tok = 0
        add_cost = 0.0
        add_lat = 0.0

        with self.db_manager.session_scope() as session:
            req_repo = RequestRepository(session)
            event_repo = EventRepository(session)
            ver_repo = VerificationRepository(session)
            model_repo = ModelRepository(session)
            registry_service = ModelRegistryService(model_repo)

            ObservabilityAgent.log_verification_event(
                request_id=request_id,
                passed=verification.passed,
                quality_score=verification.quality_score,
                escalation_recommended=verification.escalation_recommended,
                duration_ms=verification.duration_ms,
            )

            req_record = req_repo.get_by_id(request_id, include_relations=False)
            if req_record is None:
                return VerificationOutcome(verification=verification, escalated=False)

            can_escalate = (
                verification.escalation_recommended
                and routing_config.escalation.enabled
                and req_record.escalation_count < routing_config.escalation.max_escalations_per_request
            )

            if can_escalate:
                models = registry_service.list_models(enabled_only=True)
                try:
                    esc_decision = self.routing_agent.select_escalation_target(
                        models=models,
                        features=features,
                        routing_config=routing_config,
                        max_tokens=request.max_tokens,
                        current_provider=current_provider,
                        current_model=current_model,
                    )
                    AuditService.record_routing_event(
                        event_repo,
                        request_id=request_id,
                        decision=esc_decision,
                        attempt_number=1,
                        is_fallback=False,
                        is_escalation=True,
                    )

                    esc_exec = await self.execution_agent.run(
                        request_id=request_id,
                        request=request,
                        decision=esc_decision,
                        routing_config=routing_config,
                        step_order=5,
                    )

                    if esc_exec.response.success:
                        escalated = True
                        esc_provider = esc_exec.selected_provider
                        esc_model = esc_exec.selected_model
                        esc_content = esc_exec.response.content
                        add_in_tok = esc_exec.response.input_tokens
                        add_out_tok = esc_exec.response.output_tokens
                        add_lat = esc_exec.response.latency_ms

                        esc_model_rec = registry_service.get_model(esc_provider, esc_model)
                        if esc_model_rec is not None:
                            add_cost = CostCalculator.compute_cost(
                                add_in_tok,
                                add_out_tok,
                                esc_model_rec.input_cost_per_1k,
                                esc_model_rec.output_cost_per_1k,
                            )

                        # Re-evaluate escalated output
                        re_verification = await self.quality_evaluator.evaluate(
                            content=esc_content,
                            task_type=request.task_type.value,
                            require_json=request.require_json,
                            required_fields=request.required_fields,
                            routing_config=routing_config,
                            prompt_summary=f"escalated_task={request.task_type.value}",
                            judge_fn=self.judge_fn,
                        )

                        # Record initial failed verification, then escalated verification
                        AuditService.record_verification(
                            ver_repo,
                            request_id=request_id,
                            verification=verification,
                            escalation_triggered=True,
                        )
                        AuditService.record_verification(
                            ver_repo,
                            request_id=request_id,
                            verification=re_verification,
                            escalation_triggered=False,
                        )
                        ObservabilityAgent.log_escalation_event(
                            request_id=request_id,
                            from_model=f"{current_provider}/{current_model}",
                            to_model=f"{esc_provider}/{esc_model}",
                            reason=verification.escalation_reason,
                        )
                        verification = re_verification

                        req_record.escalated = True
                        req_record.escalation_count += 1
                        req_record.escalation_model = f"{esc_provider}/{esc_model}"
                        req_record.status = RequestStatus.ESCALATED.value
                        req_record.response_content = esc_content
                        req_record.input_tokens += add_in_tok
                        req_record.output_tokens += add_out_tok
                        req_record.total_tokens += add_in_tok + add_out_tok
                        req_record.actual_cost_usd = round(req_record.actual_cost_usd + add_cost, 8)
                        req_record.latency_ms = round(req_record.latency_ms + add_lat, 3)
                        req_record.verification_status = (
                            VerificationStatus.PASSED.value
                            if re_verification.passed
                            else VerificationStatus.FAILED.value
                        )
                    else:
                        AuditService.record_verification(
                            ver_repo,
                            request_id=request_id,
                            verification=verification,
                            escalation_triggered=False,
                        )
                        req_record.verification_status = VerificationStatus.FAILED.value
                except NoEligibleModelError as exc:
                    log_event(
                        logger,
                        logging.WARNING,
                        "escalation_no_eligible_model",
                        request_id=request_id,
                        reason=str(exc),
                    )
                    AuditService.record_verification(
                        ver_repo,
                        request_id=request_id,
                        verification=verification,
                        escalation_triggered=False,
                    )
                    req_record.verification_status = VerificationStatus.FAILED.value
            else:
                AuditService.record_verification(
                    ver_repo,
                    request_id=request_id,
                    verification=verification,
                    escalation_triggered=False,
                )
                req_record.verification_status = (
                    VerificationStatus.PASSED.value
                    if verification.passed
                    else VerificationStatus.FAILED.value
                )

            req_repo.update(req_record)

            # Capture learning feedback if verification failed or escalation occurred
            if not verification.passed or escalated:
                self.learning_agent.capture_signal(
                    event_repo=event_repo,
                    request_id=request_id,
                    prompt_hash=req_record.prompt_hash,
                    features=features,
                    original_complexity=original_complexity,
                    verification_failed=not verification.passed,
                    escalation_occurred=escalated,
                )

            span.finish(
                status="completed",
                output_summary={
                    "passed": verification.passed,
                    "quality_score": verification.quality_score,
                    "escalated": escalated,
                    "escalation_model": f"{esc_provider}/{esc_model}" if esc_model else None,
                },
            )
            AuditService.record_traces(
                event_repo,
                request_id=request_id,
                correlation_id=correlation_id,
                spans=[span],
            )

        log_event(
            logger,
            logging.INFO,
            "verification_completed",
            request_id=request_id,
            passed=verification.passed,
            quality_score=verification.quality_score,
            escalated=escalated,
        )

        return VerificationOutcome(
            verification=verification,
            escalated=escalated,
            escalation_provider=esc_provider,
            escalation_model=esc_model,
            escalated_content=esc_content,
            additional_input_tokens=add_in_tok,
            additional_output_tokens=add_out_tok,
            additional_cost_usd=add_cost,
            additional_latency_ms=add_lat,
        )
