"""Unit tests for prompt feature extraction."""

from app.ai.feature_extractor import PromptFeatureExtractor
from app.models.schemas import ChatMessage


def test_extract_simple_prompt_features() -> None:
    extractor = PromptFeatureExtractor()
    features = extractor.extract(prompt="What is the capital of France?", task_type="qa")

    assert features.word_count == 6
    assert features.question_count == 1
    assert features.estimated_token_count > 0
    assert features.requires_json is False
    assert features.requires_structured_output is False
    assert features.has_context is False
    assert features.input_message_count == 1
    assert features.task_type == "qa"


def test_extract_complex_structured_prompt_features() -> None:
    extractor = PromptFeatureExtractor()
    messages = [
        ChatMessage(role="system", content="You are a careful systems architect."),
        ChatMessage(
            role="user",
            content=(
                "Analyze the following architecture trade-offs step-by-step:\n"
                "1. Must ensure zero data loss.\n"
                "2. Must never exceed 50ms latency.\n"
                "Return valid JSON with fields root_cause and remediation.\n"
                "```python\ndef check():\n    return True\n```"
            ),
        ),
    ]
    features = extractor.extract(messages=messages, task_type="reasoning", require_json=True)

    assert features.input_message_count == 2
    assert features.has_context is True
    assert features.requires_json is True
    assert features.requires_structured_output is True
    assert features.constraint_count >= 4
    assert features.reasoning_indicator_count >= 2
    assert features.code_indicator_count >= 2
    assert features.instruction_indicator_count >= 1
