"""Pydantic schemas for API, agents, AI modules, and configuration."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.models.enums import (
    ComplexityLevel,
    ModelTier,
    ProviderName,
    RequestStatus,
    ReviewStatus,
    TaskType,
    VerificationStatus,
)


# ---------------------------------------------------------------------------
# Configuration Schemas
# ---------------------------------------------------------------------------

class ScoringWeightsConfig(BaseModel):
    capability: float = Field(ge=0.0, le=1.0)
    cost: float = Field(ge=0.0, le=1.0)
    latency: float = Field(ge=0.0, le=1.0)
    availability: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_positive_sum(self) -> "ScoringWeightsConfig":
        total = self.capability + self.cost + self.latency + self.availability
        if total <= 0:
            raise ValueError("Scoring weights must sum to a positive value.")
        return self


class ComplexityTierConfig(BaseModel):
    target_capability: float = Field(ge=0.0, le=1.0)
    min_capability: float = Field(ge=0.0, le=1.0)
    max_capability: float = Field(ge=0.0, le=1.0)
    default_expected_output_tokens: int = Field(ge=1, le=32000)

    @model_validator(mode="after")
    def validate_range(self) -> "ComplexityTierConfig":
        if self.min_capability > self.max_capability:
            raise ValueError("min_capability cannot exceed max_capability.")
        return self


class TaskRequirementConfig(BaseModel):
    min_capability: float = Field(ge=0.0, le=1.0)
    require_json: bool = False
    require_reasoning: bool = False


class ConstraintsConfig(BaseModel):
    default_max_budget_usd: float = Field(gt=0.0)
    default_max_latency_ms: float = Field(gt=0.0)
    prefer_local_for_simple: bool = False


class RetryAndFallbackConfig(BaseModel):
    max_retries: int = Field(ge=0, le=10)
    max_fallbacks: int = Field(ge=0, le=10)
    retry_base_delay_seconds: float = Field(ge=0.0, le=30.0)
    retry_max_delay_seconds: float = Field(ge=0.0, le=60.0)
    timeout_seconds: float = Field(gt=0.0, le=300.0)


class VerificationConfig(BaseModel):
    async_verification: bool = True
    quality_threshold: float = Field(ge=0.0, le=1.0)
    min_response_length: int = Field(ge=0)
    max_response_length: int = Field(ge=1)
    require_json_for_tasks: list[str] = Field(default_factory=list)
    llm_judge_enabled: bool = False
    llm_judge_weight: float = Field(ge=0.0, le=1.0, default=0.25)


class EscalationConfig(BaseModel):
    enabled: bool = True
    max_escalations_per_request: int = Field(ge=0, le=5, default=1)
    escalate_on_empty: bool = True
    escalate_on_invalid_json: bool = True
    escalate_on_missing_fields: bool = True
    min_capability_bump: float = Field(ge=0.0, le=1.0, default=0.15)


class PrivacyConfig(BaseModel):
    store_raw_prompt: bool = False
    log_raw_prompt: bool = False
    hash_algorithm: str = "sha256"


class ClassifierConfig(BaseModel):
    min_confidence_for_ml: float = Field(ge=0.0, le=1.0, default=0.45)
    fallback_enabled: bool = True
    retrain_min_accuracy: float = Field(ge=0.0, le=1.0, default=0.75)
    retrain_min_f1: float = Field(ge=0.0, le=1.0, default=0.72)
    max_accuracy_drop_tolerance: float = Field(ge=0.0, le=0.5, default=0.02)


class RoutingConfigSchema(BaseModel):
    scoring_weights: ScoringWeightsConfig
    complexity_tiers: dict[str, ComplexityTierConfig]
    task_requirements: dict[str, TaskRequirementConfig]
    constraints: ConstraintsConfig
    retry_and_fallback: RetryAndFallbackConfig
    verification: VerificationConfig
    escalation: EscalationConfig
    privacy: PrivacyConfig
    classifier: ClassifierConfig

    @field_validator("complexity_tiers")
    @classmethod
    def validate_complexity_tiers(cls, value: dict[str, ComplexityTierConfig]) -> dict[str, ComplexityTierConfig]:
        required = {ComplexityLevel.SIMPLE.value, ComplexityLevel.MODERATE.value, ComplexityLevel.COMPLEX.value}
        missing = required - set(value.keys())
        if missing:
            raise ValueError(f"Missing complexity tiers in routing config: {sorted(missing)}")
        return value


class ModelConfigEntry(BaseModel):
    provider: ProviderName
    model_name: str = Field(min_length=1, max_length=128)
    display_name: str = Field(min_length=1, max_length=128)
    tier: ModelTier = ModelTier.MEDIUM
    capability_score: float = Field(ge=0.0, le=1.0)
    input_cost_per_1k: float = Field(ge=0.0)
    output_cost_per_1k: float = Field(ge=0.0)
    avg_latency_ms: float = Field(gt=0.0)
    max_context_tokens: int = Field(gt=0)
    supports_json: bool = True
    supports_reasoning: bool = False
    supported_tasks: list[str] = Field(default_factory=lambda: ["general"])
    enabled: bool = True
    is_highest_tier: bool = False


class ModelsConfigFile(BaseModel):
    models: list[ModelConfigEntry] = Field(min_length=1)


# ---------------------------------------------------------------------------
# Feature Extraction & Classification Schemas
# ---------------------------------------------------------------------------

class PromptFeatures(BaseModel):
    estimated_token_count: int = Field(ge=0)
    char_count: int = Field(ge=0)
    word_count: int = Field(ge=0)
    sentence_count: int = Field(ge=0)
    line_count: int = Field(ge=0)
    instruction_indicator_count: int = Field(ge=0)
    constraint_count: int = Field(ge=0)
    has_context: bool = False
    requires_structured_output: bool = False
    requires_json: bool = False
    reasoning_indicator_count: int = Field(ge=0)
    code_indicator_count: int = Field(ge=0)
    input_message_count: int = Field(ge=1)
    task_type: str = TaskType.GENERAL.value
    avg_word_length: float = Field(ge=0.0)
    question_count: int = Field(ge=0)


class ClassificationResult(BaseModel):
    complexity: ComplexityLevel
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float] = Field(default_factory=dict)
    classifier_used: str
    fallback_used: bool = False
    fallback_reason: Optional[str] = None


# ---------------------------------------------------------------------------
# Routing & Provider Schemas
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str = Field(min_length=1, max_length=32)
    content: str = Field(min_length=1)


class ProviderRequest(BaseModel):
    request_id: str
    model: str
    messages: list[ChatMessage]
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=32000)
    require_json: bool = False
    timeout_seconds: float = Field(default=30.0, gt=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProviderResponse(BaseModel):
    provider: str
    model: str
    content: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    provider_request_id: Optional[str] = None
    status: Optional[str] = None
    raw_status: str = "ok"
    success: bool = True
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    retryable: bool = False
    is_rate_limit: bool = False
    is_timeout: bool = False

    @model_validator(mode="after")
    def _sync_status(self) -> "ProviderResponse":
        if self.status is None:
            self.status = "ok" if self.success else "error"
        return self


class CandidateModelScore(BaseModel):
    provider: str
    model_name: str
    capability_score: float
    estimated_cost_usd: float
    expected_latency_ms: float
    routing_score: float
    healthy: bool
    eligible: bool = True
    rejection_reason: Optional[str] = None


class RoutingDecision(BaseModel):
    selected_provider: str
    selected_model: str
    candidate_models: list[CandidateModelScore] = Field(default_factory=list)
    estimated_cost_usd: float
    expected_latency_ms: float
    routing_score: float
    selection_reason: str
    fallback_model: Optional[str] = None
    fallback_provider: Optional[str] = None
    fallback_chain: list[tuple[str, str]] = Field(default_factory=list)
    budget_filtered_count: int = 0
    latency_filtered_count: int = 0


# ---------------------------------------------------------------------------
# Verification & Escalation Schemas
# ---------------------------------------------------------------------------

class VerificationResultSchema(BaseModel):
    passed: bool
    quality_score: float = Field(ge=0.0, le=1.0)
    checks_run: dict[str, bool] = Field(default_factory=dict)
    failure_reasons: list[str] = Field(default_factory=list)
    escalation_recommended: bool = False
    escalation_reason: Optional[str] = None
    judge_used: bool = False
    judge_score: Optional[float] = None
    duration_ms: float = 0.0


# ---------------------------------------------------------------------------
# Public API Request & Response Schemas
# ---------------------------------------------------------------------------

class CompletionRequest(BaseModel):
    prompt: Optional[str] = None
    messages: Optional[list[ChatMessage]] = None
    task_type: TaskType = TaskType.GENERAL
    require_json: bool = False
    required_fields: list[str] = Field(default_factory=list)
    max_tokens: int = Field(default=512, ge=1, le=16384)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_budget_usd: Optional[float] = Field(default=None, gt=0.0)
    max_latency_ms: Optional[float] = Field(default=None, gt=0.0)
    preferred_provider: Optional[ProviderName] = None
    sync_verify: Optional[bool] = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_prompt_or_messages(self) -> "CompletionRequest":
        has_prompt = bool(self.prompt and self.prompt.strip())
        has_messages = bool(self.messages and len(self.messages) > 0)
        if not has_prompt and not has_messages:
            raise ValueError("Either 'prompt' or non-empty 'messages' must be provided.")
        return self


class CompletionResponse(BaseModel):
    request_id: str
    correlation_id: str
    status: RequestStatus
    provider: Optional[str] = None
    model: Optional[str] = None
    content: str = ""
    complexity: ComplexityLevel
    complexity_confidence: float
    classifier_fallback_used: bool = False
    routing_reason: str = ""
    fallback_used: bool = False
    retry_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    actual_cost_usd: float = 0.0
    baseline_highest_tier_cost_usd: float = 0.0
    cost_calculation_method: str = "actual_provider_usage"
    pricing_status: str = "known"
    latency_ms: float = 0.0
    completed_at: Optional[datetime] = None
    verification_status: VerificationStatus = VerificationStatus.PENDING
    quality_score: Optional[float] = None
    escalated: bool = False
    escalation_model: Optional[str] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    retryable: bool = False


class StandardErrorResponse(BaseModel):
    request_id: str
    correlation_id: Optional[str] = None
    status: str = "failed"
    error_code: str
    message: str
    retryable: bool = False
    provider: Optional[str] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ModelCreateRequest(BaseModel):
    provider: ProviderName
    model_name: str = Field(min_length=1, max_length=128)
    display_name: str = Field(min_length=1, max_length=128)
    tier: ModelTier = ModelTier.MEDIUM
    capability_score: float = Field(ge=0.0, le=1.0)
    input_cost_per_1k: float = Field(ge=0.0)
    output_cost_per_1k: float = Field(ge=0.0)
    avg_latency_ms: float = Field(gt=0.0)
    max_context_tokens: int = Field(gt=0, default=32768)
    supports_json: bool = True
    supports_reasoning: bool = False
    supported_tasks: list[str] = Field(default_factory=lambda: ["general"])
    enabled: bool = True
    is_highest_tier: bool = False


class ModelResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    provider: str
    model_name: str
    display_name: str
    tier: str
    capability_score: float
    input_cost_per_1k: float
    output_cost_per_1k: float
    avg_latency_ms: float
    max_context_tokens: int
    supports_json: bool
    supports_reasoning: bool
    supported_tasks: list[str]
    enabled: bool
    healthy: bool
    is_highest_tier: bool
    last_health_check: Optional[datetime] = None


class HealthResponse(BaseModel):
    status: str
    environment: str
    database_connected: bool
    classifier_loaded: bool
    providers: dict[str, dict[str, Any]]
    timestamp: datetime


class AgentTraceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    agent_name: str
    step_order: int
    status: str
    duration_ms: float
    input_summary: dict[str, Any]
    output_summary: dict[str, Any]
    error_message: Optional[str] = None
    created_at: datetime


class RoutingEventOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    selected_provider: str
    selected_model: str
    fallback_model: Optional[str] = None
    candidate_models: list[dict[str, Any]]
    estimated_cost_usd: float
    expected_latency_ms: float
    routing_score: float
    selection_reason: str
    attempt_number: int
    is_fallback: bool
    is_escalation: bool
    created_at: datetime


class VerificationResultOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    passed: bool
    quality_score: float
    checks_run: dict[str, bool]
    failure_reasons: list[str]
    escalation_recommended: bool
    escalation_triggered: bool
    escalation_reason: Optional[str] = None
    judge_used: bool
    judge_score: Optional[float] = None
    duration_ms: float
    created_at: datetime


class RequestDetailResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    correlation_id: str
    created_at: datetime
    completed_at: Optional[datetime] = None
    prompt_hash: str
    task_type: str
    complexity: str
    complexity_confidence: float
    classifier_used: str
    classifier_fallback_used: bool
    classifier_fallback_reason: Optional[str] = None
    selected_provider: Optional[str] = None
    selected_model: Optional[str] = None
    fallback_used: bool
    fallback_count: int
    retry_count: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    actual_cost_usd: float
    baseline_highest_tier_cost_usd: float
    cost_calculation_method: str = "actual_provider_usage"
    pricing_status: str = "known"
    latency_ms: float
    status: str
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    verification_status: str
    escalated: bool
    escalation_count: int
    escalation_model: Optional[str] = None
    verification_results: list[VerificationResultOut] = Field(default_factory=list)
    agent_traces: list[AgentTraceOut] = Field(default_factory=list)
    routing_events: list[RoutingEventOut] = Field(default_factory=list)


class FeedbackCreateRequest(BaseModel):
    corrected_label: ComplexityLevel
    review_status: ReviewStatus = ReviewStatus.APPROVED
    notes: Optional[str] = None


class ClassifierStatusResponse(BaseModel):
    model_loaded: bool
    active_model_name: Optional[str] = None
    version: Optional[str] = None
    trained_at: Optional[str] = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    comparison: dict[str, Any] = Field(default_factory=dict)
    fallback_enabled: bool = True
    model_path: str


class RetrainResponse(BaseModel):
    promoted: bool
    version: str
    reason: str
    candidate_metrics: dict[str, Any]
    previous_metrics: dict[str, Any] = Field(default_factory=dict)
    feedback_records_used: int = 0
