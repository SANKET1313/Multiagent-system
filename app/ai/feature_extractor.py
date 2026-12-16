"""Deterministic prompt feature extraction for complexity classification and routing."""

from __future__ import annotations

import re
from typing import Optional

from app.models.schemas import ChatMessage, PromptFeatures

_INSTRUCTION_KEYWORDS = {
    "analyze",
    "architect",
    "build",
    "compare",
    "convert",
    "create",
    "debug",
    "design",
    "derive",
    "evaluate",
    "explain",
    "extract",
    "format",
    "generate",
    "implement",
    "optimize",
    "prove",
    "refactor",
    "summarize",
    "translate",
    "validate",
    "write",
}

_CONSTRAINT_PATTERNS = [
    r"\bmust\b",
    r"\bshould not\b",
    r"\bnever\b",
    r"\bonly\b",
    r"\bexactly\b",
    r"\bat most\b",
    r"\bat least\b",
    r"\bwithin\b",
    r"\bwithout\b",
    r"\bconstraint\b",
    r"\brequirements?\b",
    r"\bensure\b",
    r"\binclude\b",
    r"\bexclude\b",
    r"\bdo not\b",
    r"\bdon't\b",
    r"\bstep[s]?\b",
    r"\bbullet\b",
    r"\bmax\s+\d+",
    r"\blimit\b",
]

_REASONING_KEYWORDS = {
    "why",
    "reason",
    "reasoning",
    "step-by-step",
    "step by step",
    "chain of thought",
    "trade-off",
    "tradeoff",
    "pros and cons",
    "compare",
    "evaluate",
    "prove",
    "derive",
    "root cause",
    "architecture",
    "diagnose",
    "multi-step",
    "hypothesize",
    "deduce",
    "implications",
    "edge cases",
}

_CODE_PATTERNS = [
    r"```",
    r"\bdef\s+\w+",
    r"\bclass\s+\w+",
    r"\bimport\s+\w+",
    r"\bfunction\b",
    r"\basync\b",
    r"\bawait\b",
    r"\bsql\b",
    r"\bselect\s+.+\s+from\b",
    r"\bpython\b",
    r"\btypescript\b",
    r"\bjavascript\b",
    r"\bfastapi\b",
    r"\bapi\b",
    r"\bregex\b",
    r"\balgorithm\b",
    r"\btraceback\b",
    r"\bexception\b",
]

_STRUCTURED_OUTPUT_PATTERNS = [
    r"\bjson\b",
    r"\byaml\b",
    r"\bxml\b",
    r"\bcsv\b",
    r"\bmarkdown table\b",
    r"\bschema\b",
    r"\bstructured\b",
    r"\bkey-value\b",
    r"\bfields?\b",
]


class PromptFeatureExtractor:
    """Extracts typed structural and linguistic features from prompt/messages."""

    @staticmethod
    def combine_text(
        prompt: Optional[str] = None,
        messages: Optional[list[ChatMessage]] = None,
    ) -> tuple[str, int, bool]:
        if messages:
            joined = "\n".join(m.content for m in messages if m.content)
            has_context = len(messages) > 1 or any(m.role == "system" for m in messages)
            return joined, len(messages), has_context
        text = prompt or ""
        return text, 1, False

    def extract(
        self,
        *,
        prompt: Optional[str] = None,
        messages: Optional[list[ChatMessage]] = None,
        task_type: str = "general",
        require_json: bool = False,
    ) -> PromptFeatures:
        text, message_count, multi_msg_context = self.combine_text(prompt=prompt, messages=messages)
        lowered = text.lower()

        char_count = len(text)
        words = re.findall(r"\b\w+\b", text)
        word_count = len(words)
        avg_word_length = round(sum(len(w) for w in words) / word_count, 3) if word_count > 0 else 0.0

        # Estimate tokens (~4 chars/token or ~1.3x words, blended)
        estimated_token_count = max(1, int(round((char_count / 4.0 + word_count * 1.3) / 2.0))) if text.strip() else 0

        sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
        sentence_count = len(sentences)
        line_count = len([ln for ln in text.splitlines() if ln.strip()]) if text.strip() else 0

        word_set = set(w.lower() for w in words)
        instruction_indicator_count = sum(1 for kw in _INSTRUCTION_KEYWORDS if kw in word_set)

        constraint_count = sum(
            len(re.findall(pattern, lowered)) for pattern in _CONSTRAINT_PATTERNS
        )
        # Numbered lists / bullet points often indicate multiple constraints
        bullet_lines = len(re.findall(r"(?m)^\s*(?:\d+[\.\)]|[-*])\s+", text))
        constraint_count += bullet_lines

        has_context = (
            multi_msg_context
            or char_count > 450
            or "context:" in lowered
            or "given the following" in lowered
            or "based on the" in lowered
            or "document:" in lowered
            or "```" in text
        )

        requires_json = bool(require_json or re.search(r"\bjson\b", lowered))
        requires_structured_output = bool(
            requires_json
            or any(re.search(p, lowered) for p in _STRUCTURED_OUTPUT_PATTERNS)
        )

        reasoning_indicator_count = sum(
            1 for kw in _REASONING_KEYWORDS if kw in lowered
        )
        code_indicator_count = sum(
            len(re.findall(pattern, lowered)) for pattern in _CODE_PATTERNS
        )
        question_count = text.count("?")

        return PromptFeatures(
            estimated_token_count=estimated_token_count,
            char_count=char_count,
            word_count=word_count,
            sentence_count=sentence_count,
            line_count=line_count,
            instruction_indicator_count=instruction_indicator_count,
            constraint_count=constraint_count,
            has_context=has_context,
            requires_structured_output=requires_structured_output,
            requires_json=requires_json,
            reasoning_indicator_count=reasoning_indicator_count,
            code_indicator_count=code_indicator_count,
            input_message_count=message_count,
            task_type=task_type,
            avg_word_length=avg_word_length,
            question_count=question_count,
        )
