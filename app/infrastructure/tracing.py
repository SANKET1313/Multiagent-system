"""Lightweight agent trace helper for recording execution timings."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Optional


@dataclass
class TraceSpan:
    agent_name: str
    step_order: int
    input_summary: dict[str, Any] = field(default_factory=dict)
    output_summary: dict[str, Any] = field(default_factory=dict)
    status: str = "completed"
    error_message: Optional[str] = None
    start_time: float = field(default_factory=time.perf_counter)
    duration_ms: float = 0.0

    def finish(
        self,
        *,
        status: str = "completed",
        output_summary: Optional[dict[str, Any]] = None,
        error_message: Optional[str] = None,
    ) -> "TraceSpan":
        self.duration_ms = round((time.perf_counter() - self.start_time) * 1000.0, 3)
        self.status = status
        if output_summary is not None:
            self.output_summary = output_summary
        if error_message is not None:
            self.error_message = error_message
        return self
