"""Tests for the shared metric set.

Values are checked against hand-computable cases, not against the implementation itself, so a
silent change in metric semantics would fail here.
"""

from __future__ import annotations

import numpy as np
import pytest

from income_mlops.models.metrics import (
    CV_SCORING,
    LOWER_IS_BETTER,
    PRIMARY_METRIC,
    compute_metrics,
    confusion_counts,
    flip_negated,
    summarise_cv_scores,
)


def test_primary_metric_is_pr_auc() -> None:
    assert PRIMARY_METRIC == "pr_auc"
    assert CV_SCORING[PRIMARY_METRIC] == "average_precision"


def test_brier_is_reported_as_lower_is_better() -> None:
    assert "brier" in LOWER_IS_BETTER
    # scikit-learn negates it so that higher is better; we flip it back for reporting.
    assert flip_negated("brier", -0.2) == pytest.approx(0.2)
    assert flip_negated("pr_auc", 0.8) == pytest.approx(0.8)


def test_perfect_predictions_score_perfectly() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.0, 0.1, 0.9, 1.0])
    metrics = compute_metrics(y_true, y_prob)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    assert metrics["brier"] == pytest.approx(0.005, abs=1e-9)


def test_constant_prediction_scores_the_prevalence() -> None:
    """A no-skill model's PR-AUC equals the positive prevalence — the Phase 3 floor."""
    y_true = np.array([0] * 76 + [1] * 24)
    y_prob = np.full(100, 0.24)
    assert compute_metrics(y_true, y_prob)["pr_auc"] == pytest.approx(0.24, abs=0.01)


def test_threshold_changes_only_the_classification_metrics() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.2, 0.45, 0.55, 0.8])
    low = compute_metrics(y_true, y_prob, threshold=0.3)
    high = compute_metrics(y_true, y_prob, threshold=0.6)

    assert low["pr_auc"] == high["pr_auc"]
    assert low["roc_auc"] == high["roc_auc"]
    assert low["brier"] == high["brier"]
    assert low["recall"] > high["recall"]
    assert low["predicted_positive_rate"] > high["predicted_positive_rate"]


def test_probabilities_stay_within_unit_interval_assumption() -> None:
    y_true = np.array([0, 1, 0, 1])
    metrics = compute_metrics(y_true, np.array([0.1, 0.9, 0.3, 0.7]))
    for name in ("pr_auc", "roc_auc", "f1", "precision", "recall", "brier"):
        assert 0.0 <= metrics[name] <= 1.0


def test_confusion_counts_match_a_hand_computed_case() -> None:
    y_true = np.array([0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.8, 0.9, 0.7, 0.2])
    counts = confusion_counts(y_true, y_prob, threshold=0.5)
    assert counts == {
        "true_negatives": 1,
        "false_positives": 1,
        "false_negatives": 1,
        "true_positives": 2,
    }
    assert sum(counts.values()) == len(y_true)


def test_confusion_counts_handle_a_single_predicted_class() -> None:
    """labels=[0, 1] keeps the matrix 2x2 even when one class is never predicted."""
    y_true = np.array([0, 1])
    counts = confusion_counts(y_true, np.array([0.1, 0.2]), threshold=0.5)
    assert counts["true_positives"] == 0
    assert counts["false_negatives"] == 1


def test_summarise_cv_scores_reports_mean_and_std_with_restored_signs() -> None:
    scores = {
        "test_pr_auc": np.array([0.70, 0.80]),
        "test_roc_auc": np.array([0.85, 0.87]),
        "test_f1": np.array([0.60, 0.62]),
        "test_precision": np.array([0.70, 0.72]),
        "test_recall": np.array([0.55, 0.57]),
        "test_brier": np.array([-0.12, -0.14]),  # scikit-learn negates this one
    }
    summary = summarise_cv_scores(scores)
    assert summary["pr_auc_mean"] == pytest.approx(0.75)
    assert summary["pr_auc_std"] == pytest.approx(0.05)
    assert summary["brier_mean"] == pytest.approx(0.13)
    assert summary["brier_std"] == pytest.approx(0.01)


def test_summarise_cv_scores_covers_every_configured_metric() -> None:
    scores = {f"test_{metric}": np.array([0.5, 0.5]) for metric in CV_SCORING}
    summary = summarise_cv_scores(scores)
    for metric in CV_SCORING:
        assert f"{metric}_mean" in summary
        assert f"{metric}_std" in summary
