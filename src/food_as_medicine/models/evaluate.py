from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def evaluate_classifier(
    model: object,
    features,
    target,
    labels: Sequence[str],
) -> Dict[str, Any]:
    predictions = model.predict(features)

    probabilities: np.ndarray | None = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)

    metrics = {
        "macro_f1": float(f1_score(target, predictions, average="macro")),
        "weighted_f1": float(f1_score(target, predictions, average="weighted")),
        "macro_precision": float(
            precision_score(target, predictions, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(target, predictions, average="macro", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(target, predictions, labels=labels).tolist(),
        "labels": list(labels),
        "classification_report": classification_report(
            target,
            predictions,
            labels=labels,
            output_dict=True,
            zero_division=0,
        ),
    }

    if probabilities is not None:
        metrics["mean_confidence"] = float(np.max(probabilities, axis=1).mean())
        try:
            y_bin = label_binarize(target, classes=labels)
            if y_bin.shape[1] == len(labels):
                metrics["roc_auc_per_class"] = {
                    label: float(roc_auc_score(y_bin[:, i], probabilities[:, i]))
                    for i, label in enumerate(labels)
                }
                metrics["roc_auc_macro"] = float(
                    roc_auc_score(y_bin, probabilities, multi_class="ovr", average="macro")
                )
        except (ValueError, IndexError):
            pass

    return metrics


