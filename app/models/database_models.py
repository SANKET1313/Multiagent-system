"""SQLAlchemy ORM models for LLM Cost Autopilot."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional
import uuid

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for all database models."""


class RequestRecord(Base):
    __tablename__ = "requests"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: str(uuid.uuid4()))
    correlation_id: Mapped[str] = mapped_column(String(64), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Privacy-aware prompt representation
    prompt_hash: Mapped[str] = mapped_column(String(128), index=True)
    raw_prompt: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    prompt_length: Mapped[int] = mapped_column(Integer, default=0)
    task_type: Mapped[str] = mapped_column(String(32), default="general", index=True)

    # Classification
    complexity: Mapped[str] = mapped_column(String(32), default="moderate", index=True)
    tier: Mapped[Optional[str]] = mapped_column(String(32), nullable=True, index=True)
    complexity_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    complexity_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    classifier_used: Mapped[str] = mapped_column(String(64), default="unknown")
    classifier_fallback_used: Mapped[bool] = mapped_column(Boolean, default=False)
    classifier_fallback_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    classifier_escalated: Mapped[bool] = mapped_column(Boolean, default=False)

    # Routing & Execution
    selected_provider: Mapped[Optional[str]] = mapped_column(String(32), nullable=True, index=True)
    selected_model: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    routed_model: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    routing_mode: Mapped[str] = mapped_column(String(32), default="classifier")
    fallback_used: Mapped[bool] = mapped_column(Boolean, default=False)
    fallback_count: Mapped[int] = mapped_column(Integer, default=0)
    retry_count: Mapped[int] = mapped_column(Integer, default=0)

    # Usage & Economics
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    actual_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    baseline_highest_tier_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    baseline_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    cost_calculation_method: Mapped[str] = mapped_column(String(64), default="actual_provider_usage")
    pricing_status: Mapped[str] = mapped_column(String(32), default="known")
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)

    # Outcome
    status: Mapped[str] = mapped_column(String(32), default="pending", index=True)
    error_code: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    response_content: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Verification & Escalation summary
    verification_status: Mapped[str] = mapped_column(String(32), default="pending", index=True)
    escalated: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    escalation_count: Mapped[int] = mapped_column(Integer, default=0)
    escalation_model: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)

    # Relationships
    verification_results: Mapped[list[VerificationResultRecord]] = relationship(
        back_populates="request", cascade="all, delete-orphan"
    )
    agent_traces: Mapped[list[AgentTraceRecord]] = relationship(
        back_populates="request", cascade="all, delete-orphan"
    )
    routing_events: Mapped[list[RoutingEventRecord]] = relationship(
        back_populates="request", cascade="all, delete-orphan"
    )
    learning_feedback: Mapped[list[LearningFeedbackRecord]] = relationship(
        back_populates="request", cascade="all, delete-orphan"
    )


class ModelRegistryRecord(Base):
    __tablename__ = "model_registry"
    __table_args__ = (UniqueConstraint("provider", "model_name", name="uq_provider_model"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    provider: Mapped[str] = mapped_column(String(32), index=True)
    model_name: Mapped[str] = mapped_column(String(128), index=True)
    display_name: Mapped[str] = mapped_column(String(128))
    tier: Mapped[str] = mapped_column(String(32), default="medium")
    capability_score: Mapped[float] = mapped_column(Float, default=0.5)
    input_cost_per_1k: Mapped[float] = mapped_column(Float, default=0.0)
    output_cost_per_1k: Mapped[float] = mapped_column(Float, default=0.0)
    avg_latency_ms: Mapped[float] = mapped_column(Float, default=1000.0)
    max_context_tokens: Mapped[int] = mapped_column(Integer, default=8192)
    supports_json: Mapped[bool] = mapped_column(Boolean, default=True)
    supports_reasoning: Mapped[bool] = mapped_column(Boolean, default=False)
    supported_tasks: Mapped[list[str]] = mapped_column(JSON, default=list)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    healthy: Mapped[bool] = mapped_column(Boolean, default=True)
    is_highest_tier: Mapped[bool] = mapped_column(Boolean, default=False)
    last_health_check: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class VerificationResultRecord(Base):
    __tablename__ = "verification_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(ForeignKey("requests.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    passed: Mapped[bool] = mapped_column(Boolean, default=False)
    quality_score: Mapped[float] = mapped_column(Float, default=0.0)
    checks_run: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    failure_reasons: Mapped[list[str]] = mapped_column(JSON, default=list)
    escalation_recommended: Mapped[bool] = mapped_column(Boolean, default=False)
    escalation_triggered: Mapped[bool] = mapped_column(Boolean, default=False)
    escalation_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    judge_used: Mapped[bool] = mapped_column(Boolean, default=False)
    judge_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    duration_ms: Mapped[float] = mapped_column(Float, default=0.0)

    request: Mapped[RequestRecord] = relationship(back_populates="verification_results")


class AgentTraceRecord(Base):
    __tablename__ = "agent_traces"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(ForeignKey("requests.id", ondelete="CASCADE"), index=True)
    correlation_id: Mapped[str] = mapped_column(String(64), index=True)
    agent_name: Mapped[str] = mapped_column(String(64), index=True)
    step_order: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(32), default="completed")
    duration_ms: Mapped[float] = mapped_column(Float, default=0.0)
    input_summary: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    output_summary: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    request: Mapped[RequestRecord] = relationship(back_populates="agent_traces")


class RoutingEventRecord(Base):
    __tablename__ = "routing_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(ForeignKey("requests.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    selected_provider: Mapped[str] = mapped_column(String(32))
    selected_model: Mapped[str] = mapped_column(String(128))
    fallback_model: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    candidate_models: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    expected_latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    routing_score: Mapped[float] = mapped_column(Float, default=0.0)
    selection_reason: Mapped[str] = mapped_column(Text, default="")
    budget_filtered_count: Mapped[int] = mapped_column(Integer, default=0)
    latency_filtered_count: Mapped[int] = mapped_column(Integer, default=0)
    attempt_number: Mapped[int] = mapped_column(Integer, default=1)
    is_fallback: Mapped[bool] = mapped_column(Boolean, default=False)
    is_escalation: Mapped[bool] = mapped_column(Boolean, default=False)

    request: Mapped[RequestRecord] = relationship(back_populates="routing_events")


class LearningFeedbackRecord(Base):
    __tablename__ = "learning_feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(ForeignKey("requests.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    prompt_hash: Mapped[str] = mapped_column(String(128), index=True)
    features_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    original_complexity: Mapped[str] = mapped_column(String(32))
    corrected_label: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    verification_failed: Mapped[bool] = mapped_column(Boolean, default=False)
    escalation_occurred: Mapped[bool] = mapped_column(Boolean, default=False)
    review_status: Mapped[str] = mapped_column(String(32), default="pending", index=True)
    used_for_training: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    training_version: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    request: Mapped[RequestRecord] = relationship(back_populates="learning_feedback")


class PromptExecutionLogRecord(Base):
    """Structured telemetry and cost log for Playground prompt executions."""

    __tablename__ = "prompt_execution_logs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    conversation_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    prompt: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    prompt_hash: Mapped[str] = mapped_column(String(128), index=True)
    prompt_length: Mapped[int] = mapped_column(Integer, default=0)
    complexity_level: Mapped[str] = mapped_column(String(32), index=True)
    classification_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    selected_model: Mapped[str] = mapped_column(String(128), index=True)
    provider: Mapped[str] = mapped_column(String(64), index=True)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    estimated_cost: Mapped[float] = mapped_column(Float, default=0.0)
    actual_cost: Mapped[float] = mapped_column(Float, default=0.0)
    execution_time: Mapped[float] = mapped_column(Float, default=0.0)  # milliseconds
    routing_reason: Mapped[str] = mapped_column(Text, default="")
    fallback_used: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    fallback_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    execution_status: Mapped[str] = mapped_column(String(32), default="completed", index=True)
    classification_failed: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    routing_failed: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    classification_factors: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)

