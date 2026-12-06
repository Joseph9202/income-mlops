"""The project's metric set, defined once.

Phases 3, 4 and 5 all report the same numbers. Defining them in one place is what makes the
Phase 5 quality gate meaningful: the baseline's PR-AUC and the candidate's PR-AUC are produced
by identical code, so a difference between them is a difference in the models.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    get_scorer,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)

#: The primary metric. Everything else is reported alongside it, never instead of it.
PRIMARY_METRIC: Final = "pr_auc"

#: Scorer names passed to scikit-learn's cross_validate, mapped to our metric names.
#: `neg_brier_score` is negated by scikit-learn so that "higher is better" holds everywhere;
#: `flip_negated` undoes it for reporting.
CV_SCORING: Final[dict[str, str]] = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "f1": "f1",
    "precision": "precision",
    "recall": "recall",
    "brier": "neg_brier_score",
}

#: The scorer objects actually passed to `cross_validate`.
#:
#: The threshold-based metrics are built with `zero_division=0` so they match
#: :func:`compute_metrics` exactly. Without this, a model that predicts no positives (the
#: dummy baseline does) makes scikit-learn's built-in scorers emit `UndefinedMetricWarning`
#: and the two code paths could disagree — which would quietly invalidate the Phase 5
#: comparison between the baseline and the candidate model.
CV_SCORERS: Final = {
    "pr_auc": get_scorer("average_precision"),
    "roc_auc": get_scorer("roc_auc"),
    "f1": make_scorer(f1_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "brier": get_scorer("neg_brier_score"),
}

#: Metrics scikit-learn reports negated, so they can be maximised.
_NEGATED_SCORERS: Final = frozenset({"neg_brier_score", "neg_log_loss"})

#: Metrics where a lower value is better, used when formatting reports.
LOWER_IS_BETTER: Final = frozenset({"brier"})

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int_]


def flip_negated(metric: str, value: float) -> float:
    """Restore the natural sign of a scikit-learn "neg_" scorer.

    Args:
        metric: Our metric name, e.g. ``"brier"``.
        value: The raw cross-validation score.

    Returns:
        The value with its reporting sign.
    """
    return -value if CV_SCORING.get(metric) in _NEGATED_SCORERS else value


def compute_metrics(
    y_true: IntArray,
    y_prob: FloatArray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute every reported metric for one set of predictions.

    Threshold-free metrics (PR-AUC, ROC-AUC, Brier) use the probabilities directly; the
    threshold only affects the classification metrics.

    Args:
        y_true: Binary ground-truth labels.
        y_prob: Predicted probability of the positive class.
        threshold: Decision threshold applied to obtain hard labels.

    Returns:
        A mapping of metric name to value.
    """
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "predicted_positive_rate": float(y_pred.mean()),
    }


def confusion_counts(
    y_true: IntArray,
    y_prob: FloatArray,
    threshold: float = 0.5,
) -> dict[str, int]:
    """Return the confusion matrix as named counts.

    Args:
        y_true: Binary ground-truth labels.
        y_prob: Predicted probability of the positive class.
        threshold: Decision threshold applied to obtain hard labels.

    Returns:
        A mapping with ``true_negatives``, ``false_positives``, ``false_negatives`` and
        ``true_positives`` — named because, for this business problem, a false negative
        (lost sale) costs much more than a false positive (one sales call).
    """
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def summarise_cv_scores(scores: dict[str, FloatArray]) -> dict[str, float]:
    """Reduce per-fold cross-validation scores to mean and standard deviation.

    Args:
        scores: The ``cross_validate`` result, whose keys look like ``"test_pr_auc"``.

    Returns:
        A flat mapping such as ``{"pr_auc_mean": 0.78, "pr_auc_std": 0.004, ...}``, with
        negated scorers restored to their natural sign.
    """
    summary: dict[str, float] = {}
    for metric in CV_SCORING:
        values = np.asarray(scores[f"test_{metric}"], dtype=float)
        values = np.array([flip_negated(metric, value) for value in values])
        summary[f"{metric}_mean"] = float(values.mean())
        summary[f"{metric}_std"] = float(values.std(ddof=0))
    return summary
