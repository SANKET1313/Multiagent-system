"""Training and validation script for the 4-tier Playground complexity classifier."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from classifier.features import PromptNumericFeaturesTransformer
from classifier.prompt_complexity_classifier import (
    COMPLEXITY_CATEGORIES,
    DEFAULT_PLAYGROUND_METRICS_PATH,
    DEFAULT_PLAYGROUND_MODEL_PATH,
    PromptComplexityClassifierEngine,
    _normalize_category,
)

DEFAULT_4TIER_DATASET = Path("classifier/seed_prompts_4tier.csv")


def _build_union() -> FeatureUnion:
    return FeatureUnion(
        transformer_list=[
            (
                "tfidf_word",
                TfidfVectorizer(ngram_range=(1, 2), max_features=900, sublinear_tf=True, lowercase=True),
            ),
            (
                "tfidf_char",
                TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=500, sublinear_tf=True, lowercase=True),
            ),
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("extract", PromptNumericFeaturesTransformer()),
                        ("scale", StandardScaler()),
                    ]
                ),
            ),
        ]
    )


def build_4tier_candidates(random_state: int = 42) -> dict[str, Pipeline]:
    return {
        "tfidf_4class_logreg": Pipeline(
            steps=[
                ("features", _build_union()),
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
        "tfidf_4class_rf": Pipeline(
            steps=[
                ("features", _build_union()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=60,
                        max_depth=12,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def train_playground_classifier(
    *,
    dataset_path: str | Path = DEFAULT_4TIER_DATASET,
    artifact_path: str | Path = DEFAULT_PLAYGROUND_MODEL_PATH,
    metrics_path: str | Path = DEFAULT_PLAYGROUND_METRICS_PATH,
    random_state: int = 42,
) -> dict[str, Any]:
    df = pd.read_csv(dataset_path)
    prompts = [str(p) for p in df["prompt"].tolist()]
    labels = [_normalize_category(c) for c in df["complexity"].tolist()]

    X_train, X_val, y_train, y_val = train_test_split(
        prompts,
        labels,
        test_size=0.25,
        random_state=random_state,
        stratify=labels,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    candidates = build_4tier_candidates(random_state=random_state)
    comparison: dict[str, dict[str, Any]] = {}
    label_list = list(COMPLEXITY_CATEGORIES)

    for name, pipe in candidates.items():
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
        pipe.fit(X_train, y_train)
        y_pred = [str(x) for x in pipe.predict(X_val)]
        comparison[name] = {
            "cv_macro_f1": round(float(np.mean(cv_scores)), 4),
            "cv_std": round(float(np.std(cv_scores)), 4),
            "validation": {
                "accuracy": round(float(accuracy_score(y_val, y_pred)), 4),
                "macro_f1": round(float(f1_score(y_val, y_pred, labels=label_list, average="macro", zero_division=0)), 4),
                "confusion_matrix": confusion_matrix(y_val, y_pred, labels=label_list).tolist(),
                "report": classification_report(y_val, y_pred, labels=label_list, output_dict=True, zero_division=0),
            },
        }

    best_name = max(
        comparison.keys(),
        key=lambda n: (
            comparison[n]["cv_macro_f1"],
            comparison[n]["validation"]["macro_f1"],
            comparison[n]["validation"]["accuracy"],
        ),
    )

    final_pipe = candidates[best_name]
    final_pipe.fit(prompts, labels)

    out_model = Path(artifact_path)
    out_meta = Path(metrics_path)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, out_model)

    engine = PromptComplexityClassifierEngine(model_path=out_model, metrics_path=out_meta)
    latencies: list[float] = []
    for sample in X_val:
        t0 = time.perf_counter()
        engine.classify(sample)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    payload = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset_path),
        "dataset_rows": len(prompts),
        "categories": label_list,
        "active_model_name": best_name,
        "cv_macro_f1": comparison[best_name]["cv_macro_f1"],
        "validation": comparison[best_name]["validation"],
        "comparison": comparison,
        "inference_latency_ms": {
            "mean": round(float(np.mean(latencies)), 3),
            "p95": round(float(np.percentile(latencies, 95)), 3),
            "max": round(float(np.max(latencies)), 3),
        },
        "artifact_path": str(out_model),
    }
    out_meta.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 4-tier Playground Prompt Complexity Classifier.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_4TIER_DATASET)
    parser.add_argument("--output-model", type=Path, default=DEFAULT_PLAYGROUND_MODEL_PATH)
    parser.add_argument("--output-metrics", type=Path, default=DEFAULT_PLAYGROUND_METRICS_PATH)
    args = parser.parse_args()
    result = train_playground_classifier(
        dataset_path=args.dataset,
        artifact_path=args.output_model,
        metrics_path=args.output_metrics,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
