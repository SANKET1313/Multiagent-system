"""4-class Prompt Complexity Classifier (SIMPLE, MEDIUM, COMPLEX, REASONING)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Literal, Mapping, Optional, Sequence

import joblib

from classifier.features import combine_prompt_and_messages, extract_prompt_features

ComplexityCategory = Literal["SIMPLE", "MEDIUM", "COMPLEX", "REASONING"]
COMPLEXITY_CATEGORIES: tuple[ComplexityCategory, ...] = (
    "SIMPLE",
    "MEDIUM",
    "COMPLEX",
    "REASONING",
)

COMPLEXITY_DESCRIPTIONS: dict[ComplexityCategory, str] = {
    "SIMPLE": "Basic questions, definitions and straightforward tasks",
    "MEDIUM": "Explanations, moderate coding and standard analysis",
    "COMPLEX": "Multi-step tasks, advanced programming and technical analysis",
    "REASONING": "Difficult logical problems, advanced reasoning and complex problem-solving",
}

DEFAULT_PLAYGROUND_MODEL_PATH = Path(
    "classifier/artifacts/playground_complexity_classifier.joblib"
)
DEFAULT_PLAYGROUND_METRICS_PATH = Path(
    "classifier/artifacts/playground_metrics.json"
)

logger = logging.getLogger("autopilot.playground_classifier")

_LOGIC_PUZZLE_RE = re.compile(
    r"\b(?:prove|proof|derive|derivation|theorem|lemma|induction|contradiction|"
    r"paradox|puzzle|riddle|nash\s+equilibrium|lagrangian|bellman|bayes(?:ian)?|"
    r"posterior|epistemic|formal(?:ly)?|axioms?|modal\s+logic|undecidable|"
    r"incompleteness|rice'?s\s+theorem|consensus\s+protocol|asymptotic|"
    r"competitive\s+ratio|lyapunov|markov\s+decision|fisher|kullback|kl[- ]divergence|"
    r"two-phase\s+commit|wait-free|byzantine|chinese\s+remainder|counterfactual)\b",
    re.IGNORECASE,
)
_ARCH_BUILD_RE = re.compile(
    r"\b(?:architect(?:ure)?|microservice|micro-service|end-to-end|production-ready|"
    r"pipeline|distributed|kubernetes|terraform|alembic|docker\s+compose|"
    r"zero-downtime|rollback|schema|migration|audit|refactor|circuit\s+breaker|"
    r"rate\s+limiter|load\s+harness|observability|telemetry|sse\s+gateway|"
    r"multi-agent|multi-tenant|multi-region|full-stack|rbac|"
    r"event[- ]sourced|idempotency|kafka|rabbitmq|grpc|integration\s+tests?|"
    r"failover|sharding|replication|load\s+balanc(?:er|ing))\b",
    re.IGNORECASE,
)
_EXPLANATION_MED_RE = re.compile(
    r"\b(?:explain|compare|difference(?:s)?\s+between|pros\s+and\s+cons|"
    r"summarize|extract|parse|convert|refactor|debug|write\s+a\s+(?:python|sql|"
    r"bash|javascript|typescript|pytest|dockerfile)|trade-offs?)\b",
    re.IGNORECASE,
)


class EmptyPromptError(ValueError):
    """Raised when an empty or whitespace-only prompt is supplied."""


@dataclass(slots=True)
class PromptClassificationOutput:
    """Structured complexity classification returned to the router and Playground UI."""

    complexity: ComplexityCategory
    confidence: float
    reason: str
    factors: dict[str, Any]
    probabilities: dict[str, float] = field(default_factory=dict)
    method: str = "hybrid_ml_rules"
    latency_ms: float = 0.0
    fallback_used: bool = False
    model_used: str = "tfidf_4class_logreg"

    def to_dict(self) -> dict[str, Any]:
        """Serialize into the canonical JSON payload required by API and UI."""
        return {
            "complexity": self.complexity,
            "confidence": round(float(self.confidence), 4),
            "reason": self.reason,
            "factors": dict(self.factors),
            "probabilities": {k: round(float(v), 4) for k, v in self.probabilities.items()},
            "method": self.method,
            "latency_ms": round(float(self.latency_ms), 3),
            "fallback_used": self.fallback_used,
            "model_used": self.model_used,
            "description": COMPLEXITY_DESCRIPTIONS.get(self.complexity, ""),
        }


def _normalize_category(value: str) -> ComplexityCategory:
    cleaned = str(value).strip().upper()
    if cleaned == "MODERATE":
        return "MEDIUM"
    if cleaned in COMPLEXITY_CATEGORIES:
        return cleaned  # type: ignore[return-value]
    return "MEDIUM"


def _softmax(scores: Mapping[ComplexityCategory, float]) -> dict[str, float]:
    max_s = max(scores.values())
    exps = {k: math.exp(v - max_s) for k, v in scores.items()}
    total = sum(exps.values()) or 1.0
    return {k: round(v / total, 4) for k, v in exps.items()}


def _build_factors_summary(
    raw_features: Mapping[str, Any],
    prompt_text: str,
) -> dict[str, Any]:
    """Evaluate all 8 required complexity factors beyond simple word count."""
    token_count = int(raw_features.get("token_count", 0))
    word_count = int(raw_features.get("word_count", 0))
    line_count = int(raw_features.get("line_count", 1))
    has_code_block = bool(raw_features.get("has_code_block", False))
    code_signals = int(raw_features.get("code_signal_count", 0))
    math_logic = int(raw_features.get("math_logic_count", 0))
    instruction_count = int(raw_features.get("instruction_count", 0))
    question_count = int(raw_features.get("question_count", 0))
    format_cues = int(raw_features.get("format_cue_count", 0))
    requires_structured = bool(raw_features.get("requires_structured_output", False))
    context_length = int(raw_features.get("context_length", len(prompt_text)))
    message_count = int(raw_features.get("message_count", 1))
    has_context = bool(raw_features.get("has_context", False))

    deep_reasoning_hits = len(_LOGIC_PUZZLE_RE.findall(prompt_text))
    arch_build_hits = len(_ARCH_BUILD_RE.findall(prompt_text))
    medium_hits = len(_EXPLANATION_MED_RE.findall(prompt_text))

    constraint_matches = len(
        re.findall(
            r"\b(?:must|never|always|strictly|at\s+least|at\s+most|without|"
            r"under\s+\d+|ensure|guarantee|invariant|bound)\b",
            prompt_text,
            flags=re.IGNORECASE,
        )
    )
    list_steps = len(re.findall(r"(?:^|\n)\s*(?:\d+\.|[-*])\s+", prompt_text))
    step_cues = len(
        re.findall(
            r"\b(?:step[- ]by[- ]step|first|second|third|then|finally|phase|stage)\b",
            prompt_text,
            flags=re.IGNORECASE,
        )
    )
    multi_step = bool(list_steps >= 2 or step_cues >= 1 or instruction_count >= 3)

    reasoning_score = deep_reasoning_hits * 2 + math_logic
    reasoning_level = (
        "high" if reasoning_score >= 2 else "medium" if reasoning_score == 1 else "low"
    )

    tech_score = arch_build_hits * 2 + code_signals + (1 if requires_structured else 0)
    technical_difficulty = (
        "high"
        if tech_score >= 3
        else "medium"
        if (tech_score >= 1 or medium_hits >= 1)
        else "low"
    )

    if has_code_block or code_signals >= 3 or (code_signals >= 1 and arch_build_hits >= 1):
        programming_complexity = "high" if (arch_build_hits >= 1 or line_count >= 4 or code_signals >= 3) else "medium"
    elif code_signals >= 1 or medium_hits >= 1 and any(
        kw in prompt_text.lower() for kw in ("python", "sql", "code", "regex", "function", "script", "dockerfile", "query")
    ):
        programming_complexity = "medium"
    else:
        programming_complexity = "none"

    task_count_num = max(1, list_steps + min(4, instruction_count))
    if list_steps >= 2 or instruction_count >= 4 or arch_build_hits >= 2:
        task_count = "multiple"
    elif instruction_count >= 2 or format_cues >= 1 or " and " in prompt_text.lower() and word_count > 12:
        task_count = "few"
    else:
        task_count = "single"

    if context_length > 450 or message_count >= 3 or (has_context and context_length > 220):
        context_requirement = "high"
    elif context_length > 150 or has_context or message_count == 2:
        context_requirement = "medium"
    else:
        context_requirement = "low"

    return {
        "reasoning": reasoning_level,
        "technical_difficulty": technical_difficulty,
        "programming_complexity": programming_complexity,
        "task_count": task_count,
        "task_count_estimate": task_count_num,
        "context_requirement": context_requirement,
        "constraint_count": constraint_matches,
        "multi_step": multi_step,
        "requires_structured_output": requires_structured,
        "has_code_block": has_code_block,
        "token_count": token_count,
        "word_count": word_count,
        "line_count": line_count,
        "question_count": question_count,
        "context_length": context_length,
        "deep_reasoning_signals": deep_reasoning_hits,
        "architecture_signals": arch_build_hits,
        "detected_languages": list(raw_features.get("detected_languages") or []),
    }


def _rule_score_categories(
    factors: Mapping[str, Any],
    prompt_text: str,
) -> tuple[dict[ComplexityCategory, float], str]:
    """Compute calibrated category logits across all 8 complexity dimensions."""
    scores: dict[ComplexityCategory, float] = {
        "SIMPLE": 0.0,
        "MEDIUM": 0.0,
        "COMPLEX": 0.0,
        "REASONING": 0.0,
    }

    deep_r = int(factors["deep_reasoning_signals"])
    arch_s = int(factors["architecture_signals"])
    constraints = int(factors["constraint_count"])
    multi_step = bool(factors["multi_step"])
    prog = factors["programming_complexity"]
    ctx = factors["context_requirement"]
    tokens = int(factors["token_count"])
    medium_hits = len(_EXPLANATION_MED_RE.findall(prompt_text))

    # REASONING logits (short logical puzzles, math proofs, formal derivations score high here)
    scores["REASONING"] += deep_r * 1.45
    if factors["reasoning"] == "high":
        scores["REASONING"] += 1.4
    if any(w in prompt_text.lower() for w in ("why", "puzzle", "paradox", "prove", "derive", "bayes", "theorem", "contradiction", "nash", "logic")):
        scores["REASONING"] += 0.9

    # COMPLEX logits (multi-step system building, debugging, architecture, multi-constraint tasks)
    scores["COMPLEX"] += arch_s * 1.15
    if prog == "high":
        scores["COMPLEX"] += 1.25
    if multi_step:
        scores["COMPLEX"] += 0.85
    if constraints >= 2:
        scores["COMPLEX"] += 0.8
    if ctx == "high":
        scores["COMPLEX"] += 0.65
    if factors["task_count"] == "multiple":
        scores["COMPLEX"] += 0.75

    # MEDIUM logits (explanations, comparisons, single scripts, structured extraction)
    scores["MEDIUM"] += min(2.0, medium_hits * 0.85)
    if prog == "medium":
        scores["MEDIUM"] += 1.1
    if factors["requires_structured_output"]:
        scores["MEDIUM"] += 0.75
    if factors["task_count"] == "few":
        scores["MEDIUM"] += 0.65
    if 16 <= tokens <= 75 and arch_s == 0 and deep_r == 0:
        scores["MEDIUM"] += 0.8

    # SIMPLE logits (short factual, greeting, direct lookup/translation/definition without complex steps)
    if (
        tokens <= 22
        and deep_r == 0
        and arch_s == 0
        and prog == "none"
        and not multi_step
        and constraints == 0
        and not factors["requires_structured_output"]
    ):
        scores["SIMPLE"] += 2.35
    elif tokens <= 12 and deep_r == 0 and arch_s == 0:
        scores["SIMPLE"] += 1.2

    top_cat = max(COMPLEXITY_CATEGORIES, key=lambda c: scores[c])
    reasons: list[str] = []
    if top_cat == "REASONING":
        reasons.append("deep logical, mathematical, or formal reasoning requirements")
    elif top_cat == "COMPLEX":
        reasons.append("multi-step technical, architectural, or constrained execution")
    elif top_cat == "MEDIUM":
        reasons.append("moderate explanation, comparison, or focused coding/extraction")
    else:
        reasons.append("straightforward single-step query with low structural complexity")
    return scores, "; ".join(reasons)


class PromptComplexityClassifierEngine:
    """Independent 4-tier Prompt Complexity Classifier (Rule + TF-IDF ML + optional LLM assist)."""

    def __init__(
        self,
        *,
        model_path: str | Path = DEFAULT_PLAYGROUND_MODEL_PATH,
        metrics_path: str | Path = DEFAULT_PLAYGROUND_METRICS_PATH,
        enable_llm_assist: bool = False,
        llm_assist_model: Optional[str] = None,
        llm_assist_borderline_threshold: float = 0.55,
    ) -> None:
        self.model_path = Path(model_path)
        self.metrics_path = Path(metrics_path)
        self.enable_llm_assist = enable_llm_assist
        self.llm_assist_model = llm_assist_model or os.getenv("CLASSIFIER_LLM_MODEL")
        self.llm_assist_borderline_threshold = float(llm_assist_borderline_threshold)
        self._pipeline: Any = None
        self._classes: tuple[ComplexityCategory, ...] = COMPLEXITY_CATEGORIES
        self._metadata: dict[str, Any] = {}
        self.load()

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def load(self) -> bool:
        """Load trained 4-class TF-IDF scikit-learn pipeline if available."""
        if not self.model_path.exists():
            self._pipeline = None
            return False
        try:
            self._pipeline = joblib.load(self.model_path)
            classes = getattr(self._pipeline, "classes_", None)
            if classes is not None:
                self._classes = tuple(_normalize_category(c) for c in classes)
            if self.metrics_path.exists():
                self._metadata = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            self._pipeline.predict_proba(["warmup prompt"])
            return True
        except Exception as exc:
            logger.warning("Failed to load 4-class playground classifier (%s): %s", self.model_path, exc)
            self._pipeline = None
            return False

    def _try_llm_assisted_refine(
        self,
        prompt_text: str,
        factors: Mapping[str, Any],
    ) -> Optional[tuple[ComplexityCategory, float, str]]:
        """Optional lightweight LLM classification when borderline and explicitly configured."""
        if not self.enable_llm_assist or not self.llm_assist_model:
            return None
        try:
            import litellm

            resp = litellm.completion(
                model=self.llm_assist_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Classify the prompt into exactly one label: SIMPLE, MEDIUM, COMPLEX, or REASONING. "
                            "Reply with JSON: {\"complexity\": \"...\", \"confidence\": 0.0-1.0, \"reason\": \"...\"}"
                        ),
                    },
                    {"role": "user", "content": prompt_text[:2000]},
                ],
                temperature=0.0,
                max_tokens=120,
                timeout=5.0,
            )
            raw_content = str(resp.choices[0].message.content or "").strip()
            parsed = json.loads(raw_content)
            cat = _normalize_category(parsed.get("complexity", "MEDIUM"))
            conf = float(parsed.get("confidence", 0.72))
            conf = min(0.98, max(0.45, conf))
            reason = str(parsed.get("reason") or "LLM-assisted ambiguity resolution")
            return cat, conf, reason
        except Exception as exc:
            logger.warning("LLM-assisted classification skipped (%s); keeping local score.", exc)
            return None

    def classify(
        self,
        prompt: Optional[str] = None,
        *,
        messages: Optional[Sequence[Mapping[str, Any]]] = None,
        system_prompt: Optional[str] = None,
    ) -> PromptClassificationOutput:
        """Analyze prompt complexity before LLM execution and return structured decision metadata."""
        t0 = time.perf_counter()
        text, _msg_count, _ctx_len = combine_prompt_and_messages(
            prompt, messages=messages, system_prompt=system_prompt
        )
        if not text.strip():
            raise EmptyPromptError("Prompt cannot be empty or whitespace-only.")

        raw_features = extract_prompt_features(
            prompt, messages=messages, system_prompt=system_prompt
        )
        factors = _build_factors_summary(raw_features, text)
        rule_logits, rule_summary = _rule_score_categories(factors, text)
        rule_probs = _softmax(rule_logits)

        ml_probs: dict[str, float] = {}
        fallback_used = False
        method = "hybrid_ml_rules"
        model_used = str(self._metadata.get("active_model_name", "tfidf_4class_logreg"))

        if self._pipeline is not None:
            prob_arr = self._pipeline.predict_proba([text])[0]
            ml_probs = {cat: 0.0 for cat in COMPLEXITY_CATEGORIES}
            for cls_name, p in zip(self._classes, prob_arr):
                ml_probs[cls_name] = float(p)
            # Blend ML probabilities with rule-based dimension probabilities (65% ML, 35% structural rules)
            # so adversarial short puzzles/proofs and multi-step schemas retain high calibration.
            combined_probs = {
                cat: round(0.65 * ml_probs[cat] + 0.35 * rule_probs[cat], 4)
                for cat in COMPLEXITY_CATEGORIES
            }
            norm = sum(combined_probs.values()) or 1.0
            combined_probs = {k: round(v / norm, 4) for k, v in combined_probs.items()}
        else:
            fallback_used = True
            method = "rule_based_fallback"
            model_used = "rule_based_evaluator"
            combined_probs = rule_probs

        best_cat = max(COMPLEXITY_CATEGORIES, key=lambda c: combined_probs[c])
        confidence = float(combined_probs[best_cat])

        reason = (
            f"Classified as {best_cat} ({rule_summary}; "
            f"reasoning={factors['reasoning']}, technical={factors['technical_difficulty']}, "
            f"tasks={factors['task_count']}, context={factors['context_requirement']}, "
            f"constraints={factors['constraint_count']}, multi_step={factors['multi_step']})."
        )

        # Optional LLM-assisted refinement only when borderline & explicitly enabled.
        if confidence < self.llm_assist_borderline_threshold and self.enable_llm_assist:
            assisted = self._try_llm_assisted_refine(text, factors)
            if assisted is not None:
                a_cat, a_conf, a_reason = assisted
                best_cat = a_cat
                confidence = a_conf
                method = "llm_assisted"
                reason = f"LLM-assisted refinement: {a_reason}"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return PromptClassificationOutput(
            complexity=best_cat,
            confidence=round(min(0.9999, max(0.0, confidence)), 4),
            reason=reason,
            factors=factors,
            probabilities=combined_probs,
            method=method,
            latency_ms=latency_ms,
            fallback_used=fallback_used,
            model_used=model_used,
        )
