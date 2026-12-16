"""Evaluation metrics and model comparison utilities for prompt complexity classifiers."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

CLASSES = ["simple", "moderate", "complex"]


def evaluate_predictions(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    """Compute classification metrics for a set of true and predicted complexity labels."""
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=CLASSES, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES).tolist()
    report = classification_report(
        y_true,
        y_pred,
        labels=CLASSES,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "confusion_matrix": {"labels": CLASSES, "matrix": cm},
        "per_class": {
            label: {
                "precision": round(float(report[label]["precision"]), 4),
                "recall": round(float(report[label]["recall"]), 4),
                "f1": round(float(report[label]["f1-score"]), 4),
                "support": int(report[label]["support"]),
            }
            for label in CLASSES
            if label in report
        },
    }


def select_best_model(
    candidates: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Select the best candidate model prioritizing macro_f1, then cv_macro_f1, then accuracy."""
    best_name = max(
        candidates.keys(),
        key=lambda name: (
            candidates[name]["validation_metrics"]["macro_f1"],
            candidates[name].get("cv_macro_f1", 0.0),
            candidates[name]["validation_metrics"]["accuracy"],
        ),
    )
    return best_name, candidates[best_name]


def passes_promotion_gates(
    *,
    candidate_metrics: dict[str, Any],
    previous_metrics: dict[str, Any] | None,
    min_accuracy: float,
    min_f1: float,
    max_accuracy_drop_tolerance: float,
) -> tuple[bool, str]:
    """Verify a retrained model satisfies absolute and non-regression quality gates."""
    acc = float(candidate_metrics.get("accuracy", 0.0))
    macro_f1 = float(candidate_metrics.get("macro_f1", 0.0))

    if acc < min_accuracy:
        return False, f"Accuracy {acc:.4f} is below required threshold {min_accuracy:.4f}."
    if macro_f1 < min_f1:
        return False, f"Macro F1 {macro_f1:.4f} is below required threshold {min_f1:.4f}."

    if previous_metrics:
        prev_acc = float(previous_metrics.get("accuracy", 0.0))
        prev_f1 = float(previous_metrics.get("macro_f1", 0.0))
        if acc < prev_acc - max_accuracy_drop_tolerance:
            return (
                False,
                f"Accuracy regressed from {prev_acc:.4f} to {acc:.4f} "
                f"(exceeds tolerance {max_accuracy_drop_tolerance:.4f}).",
            )
        if macro_f1 < prev_f1 - max_accuracy_drop_tolerance:
            return (
                False,
                f"Macro F1 regressed from {prev_f1:.4f} to {macro_f1:.4f} "
                f"(exceeds tolerance {max_accuracy_drop_tolerance:.4f}).",
            )

    return True, "Candidate model passed all quality and non-regression gates."


def summarize_cv_scores(scores: np.ndarray) -> float:
    return round(float(np.mean(scores)), 4) if len(scores) else 0.0
