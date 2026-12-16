"""Unit tests for prompt complexity training, inference, and deterministic fallback."""

from pathlib import Path

from app.ai.classifier import PromptComplexityClassifier
from app.ai.feature_extractor import PromptFeatureExtractor
from app.ai.training import train_and_evaluate
from app.models.enums import ComplexityLevel


def test_classifier_training_and_inference(tmp_path: Path) -> None:
    model_path = tmp_path / "classifier.joblib"
    meta_path = tmp_path / "metadata.json"

    summary = train_and_evaluate(
        dataset_path=Path("data/prompts.csv"),
        model_output_path=model_path,
        metadata_output_path=meta_path,
        force_promote=True,
    )

    assert summary["promoted"] is True
    assert "logistic_regression" in summary["comparison"]
    assert "random_forest" in summary["comparison"]
    assert summary["candidate_metrics"]["accuracy"] >= 0.75
    assert model_path.exists()
    assert meta_path.exists()

    classifier = PromptComplexityClassifier(
        model_path=model_path,
        metadata_path=meta_path,
        min_confidence_for_ml=0.40,
    )
    assert classifier.is_loaded is True

    extractor = PromptFeatureExtractor()
    simple_feat = extractor.extract(prompt="What is 2 + 2?", task_type="qa")
    complex_feat = extractor.extract(
        prompt=(
            "Architect a production-ready distributed multi-region failover gateway step-by-step. "
            "Must evaluate consistency trade-offs, derive mathematical SLA bounds, analyze split-brain "
            "edge cases, compare three deployment topologies, and return a validated JSON schema "
            "covering failure modes, security boundaries, and rollback criteria."
        ),
        task_type="reasoning",
        require_json=True,
    )

    simple_res = classifier.classify(simple_feat)
    complex_res = classifier.classify(complex_feat)

    assert simple_res.complexity == ComplexityLevel.SIMPLE
    assert simple_res.fallback_used is False
    assert complex_res.complexity == ComplexityLevel.COMPLEX
    assert complex_res.fallback_used is False


def test_classifier_deterministic_fallback_when_model_missing(tmp_path: Path) -> None:
    classifier = PromptComplexityClassifier(
        model_path=tmp_path / "nonexistent.joblib",
        metadata_path=tmp_path / "nonexistent.json",
    )
    assert classifier.is_loaded is False

    extractor = PromptFeatureExtractor()
    simple_feat = extractor.extract(prompt="Hi there", task_type="general")
    complex_feat = extractor.extract(
        prompt=(
            "Analyze why this distributed system fails under burst traffic step-by-step. "
            "1. Must diagnose root cause. 2. Must compare trade-offs. "
            "3. Must include Python code and JSON schema."
        ),
        task_type="coding",
        require_json=True,
    )

    res_simple = classifier.classify(simple_feat)
    res_complex = classifier.classify(complex_feat)

    assert res_simple.fallback_used is True
    assert res_simple.classifier_used == "rule_based_fallback"
    assert res_simple.fallback_reason is not None
    assert res_simple.complexity == ComplexityLevel.SIMPLE
    assert res_complex.fallback_used is True
    assert res_complex.complexity == ComplexityLevel.COMPLEX
