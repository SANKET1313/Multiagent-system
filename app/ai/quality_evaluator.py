"""Deterministic and optional LLM-as-a-Judge quality verification rules."""

from __future__ import annotations

import json
import re
import time
from typing import Awaitable, Callable, Optional

from app.models.schemas import RoutingConfigSchema, VerificationResultSchema


JudgeCallable = Callable[[str, str, str], Awaitable[Optional[float]]]


class QualityEvaluator:
    """Evaluates LLM response quality against structural, task, and optional judge rules."""

    @staticmethod
    def _extract_json_payload(content: str) -> tuple[bool, Optional[object]]:
        stripped = content.strip()
        if not stripped:
            return False, None
        # Strip markdown code fences if present
        fence_match = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", stripped, re.IGNORECASE)
        candidate = fence_match.group(1).strip() if fence_match else stripped
        try:
            return True, json.loads(candidate)
        except Exception:
            return False, None

    async def evaluate(
        self,
        *,
        content: str,
        task_type: str,
        require_json: bool,
        required_fields: list[str],
        routing_config: RoutingConfigSchema,
        prompt_summary: str = "",
        judge_fn: Optional[JudgeCallable] = None,
    ) -> VerificationResultSchema:
        start = time.perf_counter()
        v_cfg = routing_config.verification
        e_cfg = routing_config.escalation

        checks: dict[str, bool] = {}
        failures: list[str] = []
        score = 1.0

        stripped = (content or "").strip()

        # 1. Non-empty check
        non_empty = len(stripped) > 0
        checks["non_empty"] = non_empty
        if not non_empty:
            failures.append("Response content is empty.")
            score -= 0.7

        # 2. Length bounds
        length_ok = v_cfg.min_response_length <= len(stripped) <= v_cfg.max_response_length
        checks["length_within_bounds"] = length_ok
        if non_empty and not length_ok:
            if len(stripped) < v_cfg.min_response_length:
                failures.append(
                    f"Response length ({len(stripped)}) below minimum ({v_cfg.min_response_length})."
                )
                score -= 0.35
            else:
                failures.append(
                    f"Response length ({len(stripped)}) exceeds maximum ({v_cfg.max_response_length})."
                )
                score -= 0.15

        # 3. JSON / structured output validation
        needs_json = require_json or (task_type in v_cfg.require_json_for_tasks)
        parsed_json: Optional[object] = None
        if needs_json:
            valid_json, parsed_json = self._extract_json_payload(stripped)
            checks["valid_json"] = valid_json
            if not valid_json:
                failures.append("Response is not valid JSON as required.")
                score -= 0.45

        # 4. Required-field validation
        if required_fields:
            if isinstance(parsed_json, dict):
                missing = [f for f in required_fields if f not in parsed_json or parsed_json[f] in (None, "")]
                fields_ok = len(missing) == 0
                checks["required_fields_present"] = fields_ok
                if not fields_ok:
                    failures.append(f"Missing required JSON fields: {', '.join(missing)}.")
                    score -= 0.35
            elif needs_json:
                checks["required_fields_present"] = False
                failures.append("Required fields could not be verified because JSON object was missing.")
                score -= 0.25
            else:
                lowered = stripped.lower()
                missing = [f for f in required_fields if f.lower() not in lowered]
                fields_ok = len(missing) == 0
                checks["required_fields_present"] = fields_ok
                if not fields_ok:
                    failures.append(f"Missing required terms/fields: {', '.join(missing)}.")
                    score -= 0.30

        # 5. Task-specific checks
        task_ok = True
        if non_empty:
            if task_type == "coding":
                has_code_hint = (
                    "```" in stripped
                    or bool(re.search(r"\b(def|class|function|const|let|var|select|import|return)\b", stripped, re.I))
                )
                task_ok = has_code_hint
                if not task_ok:
                    failures.append("Coding task response lacks code syntax or code blocks.")
                    score -= 0.25
            elif task_type == "summarization":
                # Summarization shouldn't be a single cryptic word
                task_ok = len(stripped.split()) >= 5
                if not task_ok:
                    failures.append("Summarization response is too terse (<5 words).")
                    score -= 0.25
            elif task_type == "reasoning":
                task_ok = len(stripped.split()) >= 8
                if not task_ok:
                    failures.append("Reasoning task response lacks sufficient explanation.")
                    score -= 0.25
        checks["task_specific_check"] = task_ok

        # 6. Optional LLM-as-a-Judge
        judge_used = False
        judge_score: Optional[float] = None
        if v_cfg.llm_judge_enabled and judge_fn is not None and non_empty:
            try:
                j_score = await judge_fn(prompt_summary, stripped, task_type)
                if j_score is not None:
                    judge_used = True
                    judge_score = max(0.0, min(1.0, float(j_score)))
                    w = v_cfg.llm_judge_weight
                    score = (1.0 - w) * max(0.0, score) + w * judge_score
                    checks["llm_judge"] = judge_score >= v_cfg.quality_threshold
                    if judge_score < v_cfg.quality_threshold:
                        failures.append(
                            f"LLM judge score ({judge_score:.2f}) below threshold ({v_cfg.quality_threshold:.2f})."
                        )
            except Exception:
                # Never crash verification if optional judge fails
                checks["llm_judge"] = True

        final_score = round(max(0.0, min(1.0, score)), 4)
        passed = len(failures) == 0 and final_score >= v_cfg.quality_threshold

        escalation_recommended = False
        escalation_reason: Optional[str] = None
        if e_cfg.enabled and not passed:
            if not non_empty and e_cfg.escalate_on_empty:
                escalation_recommended = True
                escalation_reason = "Empty response triggered escalation."
            elif needs_json and not checks.get("valid_json", True) and e_cfg.escalate_on_invalid_json:
                escalation_recommended = True
                escalation_reason = "Invalid JSON output triggered escalation."
            elif required_fields and not checks.get("required_fields_present", True) and e_cfg.escalate_on_missing_fields:
                escalation_recommended = True
                escalation_reason = "Missing required fields triggered escalation."
            elif final_score < v_cfg.quality_threshold:
                escalation_recommended = True
                escalation_reason = (
                    f"Quality score {final_score:.2f} below threshold {v_cfg.quality_threshold:.2f}."
                )

        duration_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return VerificationResultSchema(
            passed=passed,
            quality_score=final_score,
            checks_run=checks,
            failure_reasons=failures,
            escalation_recommended=escalation_recommended,
            escalation_reason=escalation_reason,
            judge_used=judge_used,
            judge_score=judge_score,
            duration_ms=duration_ms,
        )
