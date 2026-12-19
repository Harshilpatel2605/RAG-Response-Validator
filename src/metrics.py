from typing import Any

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


def unsupported_metrics_at_threshold(
    scores: list[float], labels: list[int], threshold: float
) -> dict[str, Any]:
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length.")
    if not scores:
        raise ValueError("At least one score and label is required.")
    if not set(labels).issubset({0, 1}):
        raise ValueError("Labels must be 0 (supported) or 1 (unsupported).")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be a finite number between 0 and 1.")

    score_values = np.asarray(scores, dtype=np.float32)
    if not np.isfinite(score_values).all():
        raise ValueError("Scores must all be finite numbers.")
    label_values = np.asarray(labels, dtype=np.int8)
    predictions = (score_values < threshold).astype(np.int8)

    return {
        "threshold": float(threshold),
        "f1_unsupported": float(
            f1_score(label_values, predictions, pos_label=1, zero_division=0)
        ),
        "precision_unsupported": float(
            precision_score(label_values, predictions, pos_label=1, zero_division=0)
        ),
        "recall_unsupported": float(
            recall_score(label_values, predictions, pos_label=1, zero_division=0)
        ),
        "predicted_unsupported": int(predictions.sum()),
    }


def find_best_unsupported_threshold(
    scores: list[float], labels: list[int]
) -> dict[str, Any]:
    best = None
    for threshold in (round(value, 2) for value in np.arange(0.05, 0.951, 0.01)):
        candidate = unsupported_metrics_at_threshold(
            scores, labels, threshold
        )
        if best is None or candidate["f1_unsupported"] > best["f1_unsupported"]:
            best = candidate

    if best is None:
        raise RuntimeError("No threshold candidates were compared.")
    return best
