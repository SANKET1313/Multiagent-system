"""Training, cross-validation, latency benchmarking, and artifact export for complexity classifier."""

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
from classifier.model import (
    DEFAULT_ARTIFACT_PATH,
    DEFAULT_METRICS_PATH,
    TIER_ORDER,
    ComplexityClassifier,
    normalize_tier_name,
)

DEFAULT_DATASET_PATH = Path("classifier/seed_prompts.csv")


def build_feature_union() -> FeatureUnion:
    """Combine word TF-IDF, char TF-IDF, and structural numeric features."""
    return FeatureUnion(
        transformer_list=[
            (
                "tfidf_word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=800,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
            (
                "tfidf_char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=500,
                    sublinear_tf=True,
                    lowercase=True,
                ),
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


def build_candidate_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    """Build candidate scikit-learn classifiers sharing the hybrid TF-IDF + numeric pipeline."""
    return {
        "tfidf_logreg": Pipeline(
            steps=[
                ("features", build_feature_union()),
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
        "tfidf_random_forest": Pipeline(
            steps=[
                ("features", build_feature_union()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=50,
                        max_depth=12,
                        min_samples_leaf=1,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def _evaluate(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    labels = list(TIER_ORDER)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "confusion_matrix": {"labels": labels, "matrix": cm},
        "per_class": {
            lbl: {
                "precision": round(float(rep[lbl]["precision"]), 4),
                "recall": round(float(rep[lbl]["recall"]), 4),
                "f1": round(float(rep[lbl]["f1-score"]), 4),
                "support": int(rep[lbl]["support"]),
            }
            for lbl in labels
            if lbl in rep
        },
    }


def train_complexity_classifier(
    *,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    artifact_path: str | Path = DEFAULT_ARTIFACT_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train, cross-validate, compare, benchmark latency, and save the complexity classifier."""
    csv_path = Path(dataset_path)
    df = pd.read_csv(csv_path)
    prompts = [str(p) for p in df["prompt"].tolist()]
    labels = [normalize_tier_name(t) for t in df["tier"].tolist()]

    X_train, X_val, y_train, y_val = train_test_split(
        prompts,
        labels,
        test_size=0.25,
        random_state=random_state,
        stratify=labels,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    candidates = build_candidate_pipelines(random_state=random_state)
    comparison: dict[str, dict[str, Any]] = {}
    fitted_models: dict[str, Pipeline] = {}

    for name, pipe in candidates.items():
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
        pipe.fit(X_train, y_train)
        val_pred = [str(x) for x in pipe.predict(X_val)]
        comparison[name] = {
            "cv_macro_f1": round(float(np.mean(cv_scores)), 4),
            "cv_std": round(float(np.std(cv_scores)), 4),
            "validation": _evaluate(y_val, val_pred),
        }
        fitted_models[name] = pipe

    best_name = max(
        comparison.keys(),
        key=lambda n: (
            comparison[n]["cv_macro_f1"],
            comparison[n]["validation"]["macro_f1"],
            comparison[n]["validation"]["accuracy"],
        ),
    )

    # Fit winning pipeline on the full seed dataset before persisting for production inference.
    final_pipeline = candidates[best_name]
    final_pipeline.fit(prompts, labels)

    out_model = Path(artifact_path)
    out_meta = Path(metrics_path)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, out_model)

    # Measure real single-prompt inference latency after loading saved artifact.
    clf = ComplexityClassifier(model_path=out_model, metrics_path=out_meta)
    warmup = clf.predict("Hello")
    _ = warmup
    latencies_ms: list[float] = []
    for sample in X_val:
        t0 = time.perf_counter()
        clf.predict(sample)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    payload = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(csv_path),
        "dataset_rows": len(prompts),
        "train_rows": len(X_train),
        "val_rows": len(X_val),
        "active_model_name": best_name,
        "validation_metrics": comparison[best_name]["validation"],
        "cv_macro_f1": comparison[best_name]["cv_macro_f1"],
        "comparison": comparison,
        "inference_latency_ms": {
            "mean": round(float(np.mean(latencies_ms)), 3),
            "p95": round(float(np.percentile(latencies_ms, 95)), 3),
            "max": round(float(np.max(latencies_ms)), 3),
        },
        "artifact_path": str(out_model),
    }
    out_meta.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the TF-IDF prompt complexity classifier.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output-model", type=Path, default=DEFAULT_ARTIFACT_PATH)
    parser.add_argument("--output-metrics", type=Path, default=DEFAULT_METRICS_PATH)
    args = parser.parse_args()

    result = train_complexity_classifier(
        dataset_path=args.dataset,
        artifact_path=args.output_model,
        metrics_path=args.output_metrics,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
