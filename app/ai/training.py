"""Training and evaluation pipeline for prompt complexity classifiers."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Optional

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.ai.evaluation import (
    evaluate_predictions,
    passes_promotion_gates,
    select_best_model,
    summarize_cv_scores,
)
from app.ai.feature_extractor import PromptFeatureExtractor
from app.models.schemas import ChatMessage, PromptFeatures

NUMERIC_FEATURE_COLUMNS = [
    "estimated_token_count",
    "char_count",
    "word_count",
    "sentence_count",
    "line_count",
    "instruction_indicator_count",
    "constraint_count",
    "has_context",
    "requires_structured_output",
    "requires_json",
    "reasoning_indicator_count",
    "code_indicator_count",
    "input_message_count",
    "avg_word_length",
    "question_count",
]
CATEGORICAL_FEATURE_COLUMNS = ["task_type"]
ALL_FEATURE_COLUMNS = NUMERIC_FEATURE_COLUMNS + CATEGORICAL_FEATURE_COLUMNS


def features_to_dataframe(features_list: list[PromptFeatures]) -> pd.DataFrame:
    """Convert typed PromptFeatures objects into a deterministic DataFrame."""
    rows: list[dict[str, Any]] = []
    for feat in features_list:
        raw = feat.model_dump()
        row: dict[str, Any] = {}
        for col in NUMERIC_FEATURE_COLUMNS:
            row[col] = int(raw[col]) if isinstance(raw[col], bool) else float(raw[col])
        row["task_type"] = str(raw["task_type"])
        rows.append(row)
    return pd.DataFrame(rows, columns=ALL_FEATURE_COLUMNS)


def build_feature_dataframe_from_csv(csv_path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Load labeled prompt CSV and extract typed features for each row."""
    df = pd.read_csv(csv_path)
    extractor = PromptFeatureExtractor()
    features_list: list[PromptFeatures] = []
    labels: list[str] = []

    for _, row in df.iterrows():
        prompt = str(row["prompt"])
        task_type = str(row.get("task_type", "general"))
        require_json = str(row.get("require_json", "false")).strip().lower() in {"true", "1", "yes"}
        msg_count = int(row.get("input_message_count", 1))
        messages = None
        if msg_count > 1:
            messages = [ChatMessage(role="system", content="Context provided.")] + [
                ChatMessage(role="user", content=prompt)
            ] * (msg_count - 1)
        feat = extractor.extract(
            prompt=prompt if messages is None else None,
            messages=messages,
            task_type=task_type,
            require_json=require_json,
        )
        features_list.append(feat)
        labels.append(str(row["complexity"]).strip().lower())

    return features_to_dataframe(features_list), labels


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURE_COLUMNS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURE_COLUMNS),
        ]
    )


def build_candidate_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=150,
                        max_depth=10,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def train_and_evaluate(
    *,
    dataset_path: Path = Path("data/prompts.csv"),
    model_output_path: Path = Path("data/models/complexity_classifier.joblib"),
    metadata_output_path: Path = Path("data/models/classifier_metadata.json"),
    extra_features: Optional[list[tuple[dict[str, Any], str]]] = None,
    min_accuracy: float = 0.75,
    min_f1: float = 0.72,
    max_accuracy_drop_tolerance: float = 0.02,
    force_promote: bool = False,
) -> dict[str, Any]:
    """Train Logistic Regression & Random Forest, evaluate, compare, and conditionally promote."""
    X_df, y_labels = build_feature_dataframe_from_csv(dataset_path)

    feedback_used_count = 0
    if extra_features:
        extra_objs = [PromptFeatures.model_validate(f_dict) for f_dict, _ in extra_features]
        extra_df = features_to_dataframe(extra_objs)
        X_df = pd.concat([X_df, extra_df], ignore_index=True)
        y_labels.extend([lbl for _, lbl in extra_features])
        feedback_used_count = len(extra_features)

    X_train, X_val, y_train, y_val = train_test_split(
        X_df,
        y_labels,
        test_size=0.25,
        stratify=y_labels,
        random_state=42,
    )

    pipelines = build_candidate_pipelines(random_state=42)
    comparison: dict[str, dict[str, Any]] = {}
    trained_pipelines: dict[str, Pipeline] = {}

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, pipeline in pipelines.items():
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1_macro")
        pipeline.fit(X_train, y_train)
        preds = list(pipeline.predict(X_val))
        val_metrics = evaluate_predictions(list(y_val), preds)
        comparison[name] = {
            "cv_macro_f1": summarize_cv_scores(cv_scores),
            "validation_metrics": val_metrics,
        }
        trained_pipelines[name] = pipeline

    best_name, best_summary = select_best_model(comparison)
    best_pipeline = trained_pipelines[best_name]

    # Refit winning pipeline on full dataset before saving? Keep validation metrics transparent
    # and refit on full dataset only after validation gate passes, or keep holdout-verified fit.
    # Here we fit on full dataset for production deployment while recording holdout metrics.
    best_pipeline.fit(X_df, y_labels)

    previous_metrics: Optional[dict[str, Any]] = None
    if metadata_output_path.exists():
        try:
            prev_meta = json.loads(metadata_output_path.read_text(encoding="utf-8"))
            previous_metrics = prev_meta.get("metrics")
        except Exception:
            previous_metrics = None

    version = datetime.now(timezone.utc).strftime("v%Y%m%d%H%M%S")
    if force_promote or not model_output_path.exists():
        promoted = True
        gate_reason = "Initial model promotion." if not model_output_path.exists() else "Forced promotion."
    else:
        promoted, gate_reason = passes_promotion_gates(
            candidate_metrics=best_summary["validation_metrics"],
            previous_metrics=previous_metrics,
            min_accuracy=min_accuracy,
            min_f1=min_f1,
            max_accuracy_drop_tolerance=max_accuracy_drop_tolerance,
        )

    versions_dir = model_output_path.parent / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)
    candidate_model_path = versions_dir / f"complexity_classifier_{version}.joblib"
    joblib.dump(best_pipeline, candidate_model_path)

    metadata_payload = {
        "version": version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "active_model_name": best_name,
        "dataset_rows": len(y_labels),
        "feedback_records_used": feedback_used_count,
        "metrics": best_summary["validation_metrics"],
        "cv_macro_f1": best_summary["cv_macro_f1"],
        "comparison": comparison,
        "promoted": promoted,
        "gate_reason": gate_reason,
        "artifact_path": str(candidate_model_path),
    }
    candidate_meta_path = versions_dir / f"classifier_metadata_{version}.json"
    candidate_meta_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    if promoted:
        model_output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_pipeline, model_output_path)
        metadata_output_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    return {
        "promoted": promoted,
        "version": version,
        "reason": gate_reason,
        "active_model_name": best_name,
        "candidate_metrics": best_summary["validation_metrics"],
        "previous_metrics": previous_metrics or {},
        "comparison": comparison,
        "feedback_records_used": feedback_used_count,
    }


if __name__ == "__main__":
    result = train_and_evaluate(force_promote=True)
    print(json.dumps(result, indent=2))
