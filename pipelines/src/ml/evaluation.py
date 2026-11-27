"""Classifier evaluation: metrics, threshold sweep, baselines, confidence interval, calibration.

Every dict returned here holds only numbers, so it goes to `mlflow.log_metrics` as it is.
Pass the SAME `sample_weight` everywhere when the scored set is richer in positives than
production.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.metrics import precision_recall_fscore_support


def evaluate_classifier(
    y_true: Any, y_scores: Any, threshold: float, sample_weight: Any | None = None
) -> dict[str, float]:
    """Precision, recall, F1, predicted positive rate and support at one threshold.

    A row is predicted positive when its score is `>= threshold`. Boolean labels are
    accepted. The supports are absolute row counts, never weighted.
    """
    labels = np.asarray(y_true).astype(int)
    predicted = (np.asarray(y_scores, dtype=float) >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predicted,
        average="binary",
        pos_label=1,
        zero_division=0,
        sample_weight=sample_weight,
    )
    return {
        "threshold": float(threshold),
        "predicted_positive_rate": float(np.average(predicted, weights=sample_weight)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "support_positive": int(labels.sum()),
        "support_total": len(labels),
    }


def sweep_thresholds(y_scores: Any, num: int = 7) -> list[float]:
    """`num` evenly spaced thresholds over the range where the scores actually fall."""
    low, high = np.quantile(np.asarray(y_scores, dtype=float), [0.01, 0.99])
    return [float(threshold) for threshold in np.linspace(low, high, num=num)]


def evaluate_constant_baselines(y_true: Any, sample_weight: Any | None = None) -> dict[str, float]:
    """Metrics of the two models that ignore their input, to report beside a result.

    `baseline_majority_*`: always the majority class (weighted). `baseline_always_positive_*`:
    always positive; its precision is the positive rate, which is also the PR-AUC of a
    random score.
    """
    labels = np.asarray(y_true).astype(int)
    positive_rate = float(np.average(labels, weights=sample_weight))
    constants = {
        "baseline_majority": 1.0 if positive_rate > 0.5 else 0.0,
        "baseline_always_positive": 1.0,
    }
    metrics = {}
    for prefix, constant in constants.items():
        scores = np.full(len(labels), constant)
        result = evaluate_classifier(labels, scores, 0.5, sample_weight)
        metrics.update({f"{prefix}_{key}": result[key] for key in ("precision", "recall", "f1")})
    return metrics


def bootstrap_ci(  # noqa: PLR0913 - the options are keyword-only
    metric_fn: Callable[..., float],
    y_true: Any,
    y_scores: Any,
    *,
    sample_weight: Any | None = None,
    n_resamples: int = 1000,
    seed: int = 0,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap interval `(low, high)` of `metric_fn(y_true, y_scores)`.

    `metric_fn` also receives `sample_weight=` when weights are given. Rows are resampled
    WITHIN each class, so every resample keeps the class counts of the scored set: with
    few positives a plain resample can draw none, and the metric is then undefined.
    """
    labels = np.asarray(y_true).astype(int)
    scores = np.asarray(y_scores, dtype=float)
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if len(labels) == 0 or len(labels) != len(scores):
        raise ValueError(f"Need equal, non-empty inputs: {len(labels)} labels, {len(scores)}.")
    class_rows = [rows for rows in (np.flatnonzero(labels == c) for c in (0, 1)) if len(rows)]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_resamples):
        rows = np.concatenate([rng.choice(r, size=len(r), replace=True) for r in class_rows])
        extra = {} if weights is None else {"sample_weight": weights[rows]}
        values.append(float(metric_fn(labels[rows], scores[rows], **extra)))
    tail = (1 - confidence) / 2
    low, high = np.quantile(values, [tail, 1 - tail])
    return float(low), float(high)


def reliability_table(
    y_true: Any, y_prob: Any, *, n_bins: int = 10, sample_weight: Any | None = None
) -> list[dict[str, float]]:
    """Per equal-width probability bin: mean predicted probability against observed rate.

    One row per non-empty bin: `bin_low`, `bin_high`, `mean_predicted`, `observed_rate`,
    `weight` (sum of weights, or the row count) and `count`.
    """
    labels = np.asarray(y_true).astype(float)
    probabilities = np.asarray(y_prob, dtype=float)
    if len(labels) == 0 or probabilities.min() < 0 or probabilities.max() > 1:
        raise ValueError("Calibration needs non-empty probabilities in [0, 1], not raw scores.")
    weights = np.ones(len(labels)) if sample_weight is None else np.asarray(sample_weight, float)
    # A probability of exactly 1.0 belongs to the last bin, not to a bin of its own.
    bins = np.minimum((probabilities * n_bins).astype(int), n_bins - 1)
    table = []
    for index in np.unique(bins):
        rows = bins == index
        table.append(
            {
                "bin_low": float(index / n_bins),
                "bin_high": float((index + 1) / n_bins),
                "mean_predicted": float(np.average(probabilities[rows], weights=weights[rows])),
                "observed_rate": float(np.average(labels[rows], weights=weights[rows])),
                "weight": float(weights[rows].sum()),
                "count": int(rows.sum()),
            }
        )
    return table


def expected_calibration_error(
    y_true: Any, y_prob: Any, *, n_bins: int = 10, sample_weight: Any | None = None
) -> float:
    """Weighted mean gap between predicted probability and observed rate; 0 is perfect.

    Report it whenever a probability, or a threshold on it, is consumed downstream.
    """
    table = reliability_table(y_true, y_prob, n_bins=n_bins, sample_weight=sample_weight)
    total = sum(row["weight"] for row in table)
    gaps = (row["weight"] * abs(row["mean_predicted"] - row["observed_rate"]) for row in table)
    return float(sum(gaps) / total)
