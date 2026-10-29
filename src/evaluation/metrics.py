"""Classification metrics. Each one is explained in docs/metrics.md for the report."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def topk_accuracy(probs: np.ndarray, y_true: np.ndarray, k: int = 5) -> float:
    k = min(k, probs.shape[1])
    topk = np.argpartition(-probs, k - 1, axis=1)[:, :k]
    return float(np.mean([y in row for y, row in zip(y_true, topk)]))


def classification_metrics(y_true: np.ndarray, probs: np.ndarray, num_classes: int) -> dict:
    """Accuracy, top-5 accuracy, macro/weighted precision-recall-F1."""
    y_pred = probs.argmax(1)
    labels = list(range(num_classes))
    p_m, r_m, f_m, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "top5_accuracy": topk_accuracy(probs, y_true, 5),
        "precision_macro": float(p_m),
        "recall_macro": float(r_m),
        "f1_macro": float(f_m),
        "precision_weighted": float(p_w),
        "recall_weighted": float(r_w),
        "f1_weighted": float(f_w),
    }


def per_class_report(y_true, y_pred, class_names: list[str]) -> dict:
    return classification_report(
        y_true, y_pred, labels=list(range(len(class_names))), target_names=class_names,
        output_dict=True, zero_division=0,
    )


def confusion(y_true, y_pred, num_classes: int) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))


def most_confused_pairs(cm: np.ndarray, class_names: list[str], top: int = 15) -> list[dict]:
    """Largest off-diagonal confusion-matrix entries: (true class, predicted class, count)."""
    off = cm.copy()
    np.fill_diagonal(off, 0)
    flat = np.argsort(off, axis=None)[::-1][:top]
    pairs = []
    for f in flat:
        i, j = np.unravel_index(f, off.shape)
        if off[i, j] > 0:
            pairs.append({"true": class_names[i], "predicted": class_names[j], "count": int(off[i, j])})
    return pairs
