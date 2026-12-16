"""Fast structural, linguistic, and code feature extraction for prompt complexity."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

_WORD_RE = re.compile(r"\b\w+\b")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")
_CODE_FENCE_RE = re.compile(r"```|~~~")
_CODE_SIGNAL_RE = re.compile(
    r"(?:```|\bdef\b|\basync\s+def\b|\bclass\b|\bimport\b|\bfrom\b\s+\w+\s+\bimport\b|"
    r"\bfunction\b|\bconst\b|\blet\b|\breturn\b|\bSELECT\b|\bINSERT\b|\bUPDATE\b|"
    r"\bJOIN\b|\bGROUP\s+BY\b|\bCREATE\s+TABLE\b|\bDockerfile\b|\bkubectl\b|\bterraform\b|"
    r"\bpytest\b|\basyncio\b|=>|::|Traceback\s+\(most\s+recent)",
    re.IGNORECASE,
)
_MATH_LOGIC_RE = re.compile(
    r"\b(?:prove|proof|derive|derivation|theorem|lemma|convergence|lagrangian|"
    r"mathematical|equation|equations|probability|distribution|quantile|entropy|"
    r"kl\s+divergence|algorithm|complexity|big[- ]o|amortized|trade[- ]?offs?|"
    r"step[- ]by[- ]step|root[- ]cause|architect(?:ure)?|distributed|consensus|"
    r"linearizab\w*|deadlock|race\s+condition|invariant\w*|fault[- ]tolerant|"
    r"consistency|compare\s+and\s+contrast|evaluate|synthesize|audit)\b",
    re.IGNORECASE,
)
_INSTRUCTION_RE = re.compile(
    r"(?:^|\n)\s*(?:\d+\.|[-*])\s+|\b(?:must|should|never|always|strictly|"
    r"ensure|include|provide|explain|design|implement|build|refactor|debug|"
    r"write|create|generate|summarize|extract|convert|analyze|diagnose|"
    r"validate|verify|return|list|name)\b",
    re.IGNORECASE,
)
_FORMAT_CUE_RE = re.compile(
    r"\b(?:json|yaml|yml|xml|csv|toml|sql|markdown|schema|pydantic|"
    r"table|bullet\s*points?|columns|keys|fields|valid\s+json|structured|report)\b",
    re.IGNORECASE,
)
_CONTEXT_CUE_RE = re.compile(
    r"\b(?:context:|given\s+(?:the\s+following|this)|attached|excerpt|transcript|"
    r"below:|following\s+(?:document|log|snippet|email|notes|stack\s+trace|code))\b",
    re.IGNORECASE,
)
_LANG_SIGNALS: dict[str, re.Pattern[str]] = {
    "python": re.compile(r"\b(?:python|pydantic|fastapi|pytest|asyncio|sqlalchemy|pandas|scikit-learn)\b", re.I),
    "sql": re.compile(r"\b(?:sql|sqlite|postgres(?:ql)?|select\s+.+\s+from|join|migration|index)\b", re.I),
    "bash_shell": re.compile(r"\b(?:bash|shell|powershell|curl|docker|dockerfile|kubernetes|terraform)\b", re.I),
    "web_js_ts": re.compile(r"\b(?:javascript|typescript|react|graphql|rest\s+api|http|jwt|regex)\b", re.I),
    "natural_lang_ops": re.compile(r"\b(?:translate|spanish|french|japanese|german|haiku|synonym|tone)\b", re.I),
}

NUMERIC_FEATURE_NAMES: tuple[str, ...] = (
    "token_count",
    "char_count",
    "word_count",
    "line_count",
    "sentence_count",
    "has_code_block",
    "code_signal_count",
    "math_logic_count",
    "instruction_count",
    "question_count",
    "format_cue_count",
    "requires_structured_output",
    "language_signal_count",
    "context_length",
    "message_count",
    "avg_word_length",
)


def combine_prompt_and_messages(
    prompt: str | None = None,
    *,
    messages: Sequence[Mapping[str, Any]] | None = None,
    system_prompt: str | None = None,
) -> tuple[str, int, int]:
    """Flatten prompt, system_prompt, and chat messages into primary text and context metrics."""
    user_parts: list[str] = []
    context_chars = 0
    msg_count = 0

    if system_prompt:
        clean_sys = system_prompt.strip()
        if clean_sys:
            context_chars += len(clean_sys)

    if messages:
        for msg in messages:
            role = str(msg.get("role", "user")).lower()
            content = str(msg.get("content", "") or "").strip()
            if not content:
                continue
            msg_count += 1
            if role == "system":
                context_chars += len(content)
            else:
                user_parts.append(content)
                if len(user_parts) > 1:
                    context_chars += len(content)

    if prompt is not None and prompt.strip():
        clean_prompt = prompt.strip()
        if not user_parts:
            user_parts.append(clean_prompt)
            msg_count = max(1, msg_count)
        elif clean_prompt not in user_parts:
            user_parts.append(clean_prompt)
            msg_count += 1

    combined = "\n".join(user_parts).strip()
    if not combined and system_prompt:
        combined = system_prompt.strip()
    total_context_length = len(combined) + context_chars
    return combined, max(1, msg_count), total_context_length


def extract_prompt_features(
    prompt: str | None = None,
    *,
    messages: Sequence[Mapping[str, Any]] | None = None,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    """Extract rich deterministic prompt complexity features in <1ms without network calls."""
    text, message_count, context_length = combine_prompt_and_messages(
        prompt, messages=messages, system_prompt=system_prompt
    )
    words = _WORD_RE.findall(text)
    word_count = len(words)
    char_count = len(text)
    line_count = max(1, text.count("\n") + 1) if text else 1
    sentence_count = max(1, len([s for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()])) if text else 1

    # Fast local approximation aligned with typical BPE ratios without requiring network tiktoken files.
    token_count = max(1, int(math.ceil(max(char_count / 4.0, word_count * 1.33)))) if text else 0

    has_code_block = int(bool(_CODE_FENCE_RE.search(text)))
    code_signal_count = len(_CODE_SIGNAL_RE.findall(text))
    math_logic_count = len(_MATH_LOGIC_RE.findall(text))
    instruction_count = len(_INSTRUCTION_RE.findall(text))
    question_count = text.count("?")
    format_cue_count = len(_FORMAT_CUE_RE.findall(text))
    requires_structured_output = int(format_cue_count > 0)
    has_context_cue = int(bool(_CONTEXT_CUE_RE.search(text)) or context_length > char_count)

    detected_languages = [lang for lang, pat in _LANG_SIGNALS.items() if pat.search(text)]
    language_signal_count = sum(len(pat.findall(text)) for pat in _LANG_SIGNALS.values())
    avg_word_length = round(sum(len(w) for w in words) / max(1, word_count), 3)

    return {
        "token_count": token_count,
        "char_count": char_count,
        "word_count": word_count,
        "line_count": line_count,
        "sentence_count": sentence_count,
        "has_code_block": bool(has_code_block),
        "code_signal_count": code_signal_count,
        "math_logic_count": math_logic_count,
        "instruction_count": instruction_count,
        "question_count": question_count,
        "format_cue_count": format_cue_count,
        "requires_structured_output": bool(requires_structured_output),
        "has_context": bool(has_context_cue),
        "language_signal_count": language_signal_count,
        "detected_languages": detected_languages,
        "context_length": context_length,
        "message_count": message_count,
        "avg_word_length": avg_word_length,
    }


def features_to_vector(feat: Mapping[str, Any]) -> list[float]:
    """Convert extracted feature dict into an ordered numeric vector."""
    values: list[float] = []
    for name in NUMERIC_FEATURE_NAMES:
        raw = feat.get(name, 0.0)
        values.append(float(int(raw) if isinstance(raw, bool) else raw))
    return values


class PromptNumericFeaturesTransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer turning raw prompt strings into dense numeric feature matrices."""

    def fit(self, X: Sequence[str], y: Any = None) -> "PromptNumericFeaturesTransformer":
        return self

    def transform(self, X: Sequence[str]) -> np.ndarray:
        rows = [features_to_vector(extract_prompt_features(str(text))) for text in X]
        return np.asarray(rows, dtype=np.float64)
