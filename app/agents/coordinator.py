"""Coordinator agent: orchestrates triage, routing, execution, persistence, and verification."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import uuid
from typing import Optional

from fastapi import BackgroundTasks

from app.agents.execution_agent import ExecutionAgent
from app.agents.observability_agent import ObservabilityAgent
from app.agents.routing_agent import RoutingAgent
from app.agents.triage_agent import TriageAgent
from app.agents.verifier_agent import VerifierAgent
from app.ai.routing_optimizer import NoEligibleModelError
from app.infrastructure.database import DatabaseManager
from app.infrastructure.logging import correlation_id_ctx, get_logger, log_event, request_id_ctx
from app.models.enums import RequestStatus, VerificationStatus
from app.models.schemas import CompletionRequest, CompletionResponse
from app.repositories.event_repository import EventRepository
from app.repositories.model_repository import ModelRepository
from app.repositories.request_repository import RequestRepository
from app.services.audit_service import AuditService
from app.services.configuration_service import ConfigurationService
from app.services.cost_calculator import CostCalculator
from app.services.model_registry import ModelRegistryService

logger = get_logger(__name__)


class CoordinatorAgent:
    """Central multi-agent workflow coordinator for completion requests."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        config_service: ConfigurationService,
        triage_agent: TriageAgent,
        routing_agent: RoutingAgent,
        execution_agent: ExecutionAgent,
        verifier_agent: VerifierAgent,
        observability_agent: ObservabilityAgent,
    ) -> None:
        self.db_manager = db_manager
        self.config_service = config_service
        self.triage_agent = triage_agent
        self.routing_agent = routing_agent
        self.execution_agent = execution_agent
        self.verifier_agent = verifier_agent
        self.observability_agent = observability_agent

    async def handle_completion(
        self,
        request: CompletionRequest,
        *,
        correlation_id: Optional[str] = None,
        background_tasks: Optional[BackgroundTasks] = None,
    ) -> CompletionResponse:
        request_id = str(uuid.uuid4())
        corr_id = correlation_id or str(uuid.uuid4())

        tok_corr = correlation_id_ctx.set(corr_id)
        tok_req = request_id_ctx.set(request_id)
        try:
            routing_cfg = self.config_service.routing_config
            combined_text, _, _ = self.triage_agent.feature_extractor.combine_text(
                prompt=request.prompt, messages=request.messages
            )

            # 1. Triage
            triage_out = self.triage_agent.run(request, step_order=1)
            features = triage_out.features
            classification = triage_out.classification

            # 2. Persist initial request + run Routing
            with self.db_manager.session_scope() as session:
                req_repo = RequestRepository(session)
                model_repo = ModelRepository(session)
                event_repo = EventRepository(session)
                registry_service = ModelRegistryService(model_repo)

                req_record = AuditService.create_request_record(
                    req_repo,
                    request_id=request_id,
                    correlation_id=corr_id,
                    prompt_text=combined_text,
                    task_type=request.task_type.value,
                    classification=classification,
                    store_raw_prompt=routing_cfg.privacy.store_raw_prompt,
                    hash_algorithm=routing_cfg.privacy.hash_algorithm,
                )

                all_models = registry_service.list_models(enabled_only=False)
                try:
                    routing_out = self.routing_agent.run(
                        models=all_models,
                        complexity=classification.complexity.value,
                        features=features,
                        routing_config=routing_cfg,
                        request=request,
                        step_order=2,
                    )
                except NoEligibleModelError as exc:
                    req_record.status = RequestStatus.FAILED.value
                    req_record.error_code = "no_eligible_model"
                    req_record.error_message = str(exc)
                    req_record.completed_at = datetime.now(timezone.utc)
                    req_record.verification_status = VerificationStatus.SKIPPED.value
                    req_repo.update(req_record)
                    AuditService.record_traces(
                        event_repo,
                        request_id=request_id,
                        correlation_id=corr_id,
                        spans=[triage_out.trace, self.routing_agent_failed_span(str(exc))],
                    )
                    self.observability_agent.log_request_failed(
                        request_id=request_id,
                        error_code="no_eligible_model",
                        error_message=str(exc),
                    )
                    return CompletionResponse(
                        request_id=request_id,
                        correlation_id=corr_id,
                        status=RequestStatus.FAILED,
                        complexity=classification.complexity,
                        complexity_confidence=classification.confidence,
                        classifier_fallback_used=classification.fallback_used,
                        routing_reason=str(exc),
                        completed_at=req_record.completed_at,
                        verification_status=VerificationStatus.SKIPPED,
                        error_code="no_eligible_model",
                        error_message=str(exc),
                        retryable=False,
                    )

                decision = routing_out.decision
                AuditService.record_routing_event(
                    event_repo,
                    request_id=request_id,
                    decision=decision,
                    attempt_number=1,
                    is_fallback=False,
                    is_escalation=False,
                )

            # 3. Execute with retry and cross-provider fallback
            exec_out = await self.execution_agent.run(
                request_id=request_id,
                request=request,
                decision=decision,
                routing_config=routing_cfg,
                step_order=3,
            )

            # 4. Update request metrics & persistence
            with self.db_manager.session_scope() as session:
                req_repo = RequestRepository(session)
                model_repo = ModelRepository(session)
                event_repo = EventRepository(session)
                registry_service = ModelRegistryService(model_repo)
                all_models = registry_service.list_models(enabled_only=False)

                req_record = req_repo.get_by_id(request_id, include_relations=False)
                assert req_record is not None

                # Log all provider attempts and record fallback attempts in routing_events
                for attempt in exec_out.attempts:
                    self.observability_agent.log_provider_attempt(
                        request_id=request_id,
                        provider=attempt.provider,
                        model=attempt.model,
                        attempt_number=attempt.attempt_number,
                        is_fallback=attempt.is_fallback,
                        success=attempt.response.success,
                        retries_on_target=attempt.retries_on_target,
                        latency_ms=attempt.response.latency_ms,
                        error_code=attempt.response.error_code,
                    )
                    if attempt.is_fallback:
                        fb_model = registry_service.get_model(attempt.provider, attempt.model)
                        fb_est_cost = (
                            CostCalculator.estimate_for_model(
                                estimated_input_tokens=features.estimated_token_count,
                                expected_output_tokens=min(
                                    request.max_tokens,
                                    routing_cfg.complexity_tiers[
                                        classification.complexity.value
                                    ].default_expected_output_tokens,
                                ),
                                model=fb_model,
                            )
                            if fb_model
                            else 0.0
                        )
                        fb_decision = decision.model_copy(
                            update={
                                "selected_provider": attempt.provider,
                                "selected_model": attempt.model,
                                "estimated_cost_usd": fb_est_cost,
                                "selection_reason": (
                                    f"Fallback attempt #{attempt.attempt_number} after primary failure."
                                ),
                            }
                        )
                        AuditService.record_routing_event(
                            event_repo,
                            request_id=request_id,
                            decision=fb_decision,
                            attempt_number=attempt.attempt_number,
                            is_fallback=True,
                            is_escalation=False,
                        )

                traces_to_save = [triage_out.trace, routing_out.trace]
                if exec_out.trace is not None:
                    traces_to_save.append(exec_out.trace)
                AuditService.record_traces(
                    event_repo,
                    request_id=request_id,
                    correlation_id=corr_id,
                    spans=traces_to_save,
                )

                req_record.selected_provider = exec_out.selected_provider
                req_record.selected_model = exec_out.selected_model
                req_record.fallback_used = exec_out.fallback_used
                req_record.fallback_count = exec_out.fallback_count
                req_record.retry_count = exec_out.total_retries
                req_record.estimated_cost_usd = decision.estimated_cost_usd

                if not exec_out.response.success:
                    req_record.status = RequestStatus.FAILED.value
                    req_record.error_code = exec_out.response.error_code or "provider_failure"
                    req_record.error_message = exec_out.response.error_message or "All providers failed."
                    req_record.latency_ms = exec_out.response.latency_ms
                    req_record.completed_at = datetime.now(timezone.utc)
                    req_record.verification_status = VerificationStatus.SKIPPED.value
                    req_repo.update(req_record)
                    self.observability_agent.log_request_failed(
                        request_id=request_id,
                        error_code=req_record.error_code,
                        error_message=req_record.error_message,
                    )
                    return CompletionResponse(
                        request_id=request_id,
                        correlation_id=corr_id,
                        status=RequestStatus.FAILED,
                        provider=exec_out.selected_provider,
                        model=exec_out.selected_model,
                        content="",
                        complexity=classification.complexity,
                        complexity_confidence=classification.confidence,
                        classifier_fallback_used=classification.fallback_used,
                        routing_reason=decision.selection_reason,
                        fallback_used=exec_out.fallback_used,
                        retry_count=exec_out.total_retries,
                        estimated_cost_usd=decision.estimated_cost_usd,
                        latency_ms=exec_out.response.latency_ms,
                        completed_at=req_record.completed_at,
                        verification_status=VerificationStatus.SKIPPED,
                        error_code=req_record.error_code,
                        error_message=req_record.error_message,
                        retryable=exec_out.response.retryable,
                    )

                used_model = registry_service.get_model(exec_out.selected_provider, exec_out.selected_model)
                cost_res = CostCalculator.calculate_request_cost(
                    input_tokens=exec_out.response.input_tokens,
                    output_tokens=exec_out.response.output_tokens,
                    estimated_input_tokens=features.estimated_token_count,
                    response_content=exec_out.response.content,
                    model=used_model,
                    all_models=all_models,
                )
                actual_cost = cost_res.actual_cost_usd
                baseline_cost = cost_res.baseline_highest_tier_cost_usd
                registry_service.record_observed_latency(
                    exec_out.selected_provider, exec_out.selected_model, exec_out.response.latency_ms
                )

                completed_at = datetime.now(timezone.utc)
                req_record.status = RequestStatus.COMPLETED.value
                req_record.input_tokens = cost_res.input_tokens
                req_record.output_tokens = cost_res.output_tokens
                req_record.prompt_tokens = cost_res.input_tokens
                req_record.completion_tokens = cost_res.output_tokens
                req_record.total_tokens = cost_res.total_tokens
                req_record.routed_model = f"{exec_out.selected_provider}/{exec_out.selected_model}"
                req_record.actual_cost_usd = actual_cost
                req_record.cost_usd = actual_cost
                req_record.baseline_highest_tier_cost_usd = baseline_cost
                req_record.baseline_cost_usd = baseline_cost
                req_record.cost_calculation_method = cost_res.calculation_method
                req_record.pricing_status = cost_res.pricing_status
                req_record.latency_ms = exec_out.response.latency_ms
                req_record.completed_at = completed_at
                req_record.response_content = exec_out.response.content
                req_record.verification_status = VerificationStatus.PENDING.value
                req_repo.update(req_record)

            self.observability_agent.log_request_completed(
                request_id=request_id,
                provider=exec_out.selected_provider,
                model=exec_out.selected_model,
                complexity=classification.complexity.value,
                latency_ms=exec_out.response.latency_ms,
                total_tokens=cost_res.total_tokens,
                actual_cost_usd=actual_cost,
                fallback_used=exec_out.fallback_used,
            )

            use_async_verify = (
                not request.sync_verify
                if request.sync_verify is not None
                else routing_cfg.verification.async_verification
            )

            if use_async_verify and background_tasks is not None:
                background_tasks.add_task(
                    self.verifier_agent.verify_and_maybe_escalate,
                    request_id=request_id,
                    correlation_id=corr_id,
                    request=request,
                    features=features,
                    original_complexity=classification.complexity.value,
                    response_content=exec_out.response.content,
                    current_provider=exec_out.selected_provider,
                    current_model=exec_out.selected_model,
                    routing_config=routing_cfg,
                )
                return CompletionResponse(
                    request_id=request_id,
                    correlation_id=corr_id,
                    status=RequestStatus.COMPLETED,
                    provider=exec_out.selected_provider,
                    model=exec_out.selected_model,
                    content=exec_out.response.content,
                    complexity=classification.complexity,
                    complexity_confidence=classification.confidence,
                    classifier_fallback_used=classification.fallback_used,
                    routing_reason=decision.selection_reason,
                    fallback_used=exec_out.fallback_used,
                    retry_count=exec_out.total_retries,
                    input_tokens=cost_res.input_tokens,
                    output_tokens=cost_res.output_tokens,
                    total_tokens=cost_res.total_tokens,
                    estimated_cost_usd=decision.estimated_cost_usd,
                    actual_cost_usd=actual_cost,
                    baseline_highest_tier_cost_usd=baseline_cost,
                    cost_calculation_method=cost_res.calculation_method,
                    pricing_status=cost_res.pricing_status,
                    latency_ms=exec_out.response.latency_ms,
                    completed_at=completed_at,
                    verification_status=VerificationStatus.PENDING,
                )

            # Synchronous verification path
            ver_out = await self.verifier_agent.verify_and_maybe_escalate(
                request_id=request_id,
                correlation_id=corr_id,
                request=request,
                features=features,
                original_complexity=classification.complexity.value,
                response_content=exec_out.response.content,
                current_provider=exec_out.selected_provider,
                current_model=exec_out.selected_model,
                routing_config=routing_cfg,
            )

            final_content = ver_out.escalated_content if ver_out.escalated and ver_out.escalated_content is not None else exec_out.response.content
            final_status = RequestStatus.ESCALATED if ver_out.escalated else RequestStatus.COMPLETED
            final_in_tokens = cost_res.input_tokens + ver_out.additional_input_tokens
            final_out_tokens = cost_res.output_tokens + ver_out.additional_output_tokens
            final_cost = round(actual_cost + ver_out.additional_cost_usd, 8)
            final_latency = round(exec_out.response.latency_ms + ver_out.additional_latency_ms, 3)

            return CompletionResponse(
                request_id=request_id,
                correlation_id=corr_id,
                status=final_status,
                provider=ver_out.escalation_provider or exec_out.selected_provider,
                model=ver_out.escalation_model or exec_out.selected_model,
                content=final_content,
                complexity=classification.complexity,
                complexity_confidence=classification.confidence,
                classifier_fallback_used=classification.fallback_used,
                routing_reason=decision.selection_reason,
                fallback_used=exec_out.fallback_used,
                retry_count=exec_out.total_retries,
                input_tokens=final_in_tokens,
                output_tokens=final_out_tokens,
                total_tokens=final_in_tokens + final_out_tokens,
                estimated_cost_usd=decision.estimated_cost_usd,
                actual_cost_usd=final_cost,
                baseline_highest_tier_cost_usd=baseline_cost,
                cost_calculation_method=cost_res.calculation_method,
                pricing_status=cost_res.pricing_status,
                latency_ms=final_latency,
                completed_at=completed_at,
                verification_status=(
                    VerificationStatus.PASSED
                    if ver_out.verification.passed
                    else VerificationStatus.FAILED
                ),
                quality_score=ver_out.verification.quality_score,
                escalated=ver_out.escalated,
                escalation_model=(
                    f"{ver_out.escalation_provider}/{ver_out.escalation_model}"
                    if ver_out.escalated and ver_out.escalation_model
                    else None
                ),
            )
        finally:
            correlation_id_ctx.reset(tok_corr)
            request_id_ctx.reset(tok_req)

    @staticmethod
    def routing_agent_failed_span(error_message: str):
        from app.infrastructure.tracing import TraceSpan

        span = TraceSpan(agent_name="routing_agent", step_order=2)
        return span.finish(status="failed", error_message=error_message)
