"""Tests for threshold selection, segment metrics and the quality gate."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from income_mlops.config import Config
from income_mlops.models.evaluate import (
    THRESHOLD_FILENAME,
    ModelEvaluation,
    age_segments,
    evaluate_model,
    fit_baseline,
    max_group_gaps,
    passes_quality_gate,
    run_evaluation,
    segment_metrics,
    select_threshold,
)
from income_mlops.models.train import train
from tests.data.conftest import make_adult_frame


@pytest.fixture
def labels_and_scores() -> tuple[np.ndarray, np.ndarray]:
    """A well-separated but imperfect scoring, so thresholds genuinely differ."""
    rng = np.random.default_rng(42)
    y_true = np.array([0] * 300 + [1] * 100)
    scores = np.concatenate([rng.beta(2, 6, size=300), rng.beta(6, 2, size=100)])
    return y_true, scores


# --------------------------------------------------------------------------- threshold


def test_max_f1_threshold_beats_the_naive_cut(
    labels_and_scores: tuple[np.ndarray, np.ndarray],
) -> None:
    y_true, scores = labels_and_scores
    tuned = select_threshold(y_true, scores, "max_f1")
    naive = select_threshold(y_true, scores, "fixed_05")
    assert tuned.val_f1 >= naive.val_f1


def test_threshold_is_inside_the_unit_interval(
    labels_and_scores: tuple[np.ndarray, np.ndarray],
) -> None:
    for strategy in ("max_f1", "max_precision_recall_balance", "fixed_05"):
        choice = select_threshold(*labels_and_scores, strategy)
        assert 0.0 <= choice.value <= 1.0
        assert choice.strategy == strategy


def test_fixed_strategy_returns_exactly_half(
    labels_and_scores: tuple[np.ndarray, np.ndarray],
) -> None:
    assert select_threshold(*labels_and_scores, "fixed_05").value == 0.5


def test_balance_strategy_brings_precision_and_recall_together(
    labels_and_scores: tuple[np.ndarray, np.ndarray],
) -> None:
    balanced = select_threshold(*labels_and_scores, "max_precision_recall_balance")
    gap = abs(balanced.val_precision - balanced.val_recall)
    naive = select_threshold(*labels_and_scores, "fixed_05")
    assert gap <= abs(naive.val_precision - naive.val_recall)


def test_unknown_strategy_is_rejected(
    labels_and_scores: tuple[np.ndarray, np.ndarray],
) -> None:
    with pytest.raises(ValueError, match="unknown threshold strategy"):
        select_threshold(*labels_and_scores, "coin_flip")


def test_threshold_selection_is_deterministic(
    labels_and_scores: tuple[np.ndarray, np.ndarray],
) -> None:
    first = select_threshold(*labels_and_scores, "max_f1")
    second = select_threshold(*labels_and_scores, "max_f1")
    assert first == second


# --------------------------------------------------------------------------- quality gate


def _evaluation(name: str, pr_auc: float) -> ModelEvaluation:
    return ModelEvaluation(
        name=name,
        threshold=0.5,
        metrics={
            "pr_auc": pr_auc,
            "roc_auc": 0.9,
            "f1": 0.7,
            "precision": 0.7,
            "recall": 0.7,
            "brier": 0.1,
            "predicted_positive_rate": 0.2,
        },
        confusion={
            "true_negatives": 1,
            "false_positives": 1,
            "false_negatives": 1,
            "true_positives": 1,
        },
    )


@pytest.mark.parametrize(
    ("candidate_score", "margin", "expected"),
    [
        (0.83, 0.01, True),  # clear win
        (0.765, 0.01, False),  # better, but by less than the required margin
        (0.77, 0.01, True),  # exactly the margin counts as meeting it
        (0.76, 0.01, False),  # a tie is not a win
        (0.70, 0.01, False),  # worse
        (0.77, 0.00, True),  # any improvement passes a zero margin
    ],
)
def test_quality_gate_respects_the_margin(
    candidate_score: float, margin: float, expected: bool
) -> None:
    baseline = _evaluation("logistic_regression", 0.76)
    candidate = _evaluation("lightgbm", candidate_score)
    assert passes_quality_gate(candidate, baseline, margin) is expected


def test_quality_gate_uses_pr_auc_not_roc_auc() -> None:
    """A model that wins on ROC-AUC but loses on PR-AUC must still fail."""
    baseline = _evaluation("logistic_regression", 0.80)
    candidate = replace(
        _evaluation("lightgbm", 0.70),
        metrics={**_evaluation("lightgbm", 0.70).metrics, "roc_auc": 0.99},
    )
    assert passes_quality_gate(candidate, baseline, 0.0) is False


# --------------------------------------------------------------------------- segments


def test_age_segments_use_the_configured_bins(default_config: Config) -> None:
    ages = pd.Series([18, 30, 40, 50, 60, 80])
    segments = age_segments(ages, default_config.evaluation.age_bins)
    assert segments.nunique() == 6
    assert segments.iloc[0] == "(16, 25]"


def test_segment_metrics_cover_every_sensitive_attribute(default_config: Config) -> None:
    frame = make_adult_frame(n_rows=400)
    rng = np.random.default_rng(0)
    y_true = frame[default_config.features.target].to_numpy()
    y_prob = np.clip(y_true * 0.6 + rng.normal(0.2, 0.15, len(frame)), 0, 1)

    segments = segment_metrics(frame, y_true, y_prob, 0.5, default_config)

    assert set(segments["attribute"]) == {*default_config.features.sensitive, "age_group"}
    assert (segments["n"] > 0).all()
    for rate in ("precision", "recall", "predicted_positive_rate", "actual_positive_rate"):
        assert segments[rate].between(0.0, 1.0).all()


def test_segment_sizes_add_up_to_the_split(default_config: Config) -> None:
    frame = make_adult_frame(n_rows=400)
    y_true = frame[default_config.features.target].to_numpy()
    y_prob = np.full(len(frame), 0.3)
    segments = segment_metrics(frame, y_true, y_prob, 0.5, default_config)
    for attribute in segments["attribute"].unique():
        assert segments[segments["attribute"] == attribute]["n"].sum() == len(frame)


def test_small_groups_are_excluded_from_the_max_gap() -> None:
    """A 3-row group with a 100% rate must not drive the reported disparity."""
    segments = pd.DataFrame(
        [
            {
                "attribute": "sex",
                "group": "Female",
                "n": 500,
                "actual_positive_rate": 0.1,
                "precision": 0.70,
                "recall": 0.60,
                "predicted_positive_rate": 0.10,
            },
            {
                "attribute": "sex",
                "group": "Male",
                "n": 500,
                "actual_positive_rate": 0.3,
                "precision": 0.75,
                "recall": 0.65,
                "predicted_positive_rate": 0.30,
            },
            {
                "attribute": "sex",
                "group": "Tiny",
                "n": 3,
                "actual_positive_rate": 1.0,
                "precision": 1.00,
                "recall": 1.00,
                "predicted_positive_rate": 1.00,
            },
        ]
    )
    gaps = max_group_gaps(segments, min_size=50)
    assert gaps.loc[0, "precision"] == pytest.approx(0.05)
    assert gaps.loc[0, "recall"] == pytest.approx(0.05)
    assert gaps.loc[0, "groups_compared"] == 2


# --------------------------------------------------------------------------- end to end


@pytest.fixture
def trained_config(default_config: Config, tmp_path: Path) -> Config:
    """A tiny trained challenger, with its own MLflow backend and output directories."""
    config = default_config.model_copy(
        update={
            "tuning": default_config.tuning.model_copy(
                update={"n_trials": 2, "cv_folds": 2, "pruning": False}
            ),
            "model": default_config.model.model_copy(
                update={"n_estimators": 30, "early_stopping_rounds": 5}
            ),
            "evaluation": default_config.evaluation.model_copy(
                update={"permutation_repeats": 1, "min_segment_size": 5, "pr_auc_margin": 0.0}
            ),
            "mlflow": default_config.mlflow.model_copy(
                update={"tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}"}
            ),
            "paths": default_config.paths.model_copy(
                update={
                    "processed_dir": tmp_path / "processed",
                    "reports_dir": tmp_path / "reports",
                    "artifacts_dir": tmp_path / "artifacts",
                }
            ),
        }
    )
    for name, seed in (("train", 1), ("val", 2), ("test", 3)):
        path = config.processed_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        make_adult_frame(n_rows=400 if name == "train" else 200, seed=seed).to_parquet(
            path, index=False
        )
    train(config)
    return config


def test_run_evaluation_writes_every_artifact(trained_config: Config) -> None:
    summary = run_evaluation(trained_config)

    reports = trained_config.paths.reports_dir
    assert (reports / "evaluation.md").is_file()
    assert (reports / "evaluation.json").is_file()
    for figure in ("pr_curve", "roc_curve", "calibration_curve", "permutation_importance"):
        assert (reports / f"{figure}.png").is_file()

    saved = json.loads(
        (trained_config.paths.artifacts_dir / THRESHOLD_FILENAME).read_text(encoding="utf-8")
    )
    assert saved["value"] == summary["threshold"]["value"]
    assert saved["strategy"] == trained_config.evaluation.threshold_strategy


def test_report_mentions_the_gate_outcome_and_threshold(trained_config: Config) -> None:
    summary = run_evaluation(trained_config)
    report = (trained_config.paths.reports_dir / "evaluation.md").read_text(encoding="utf-8")

    assert "Quality gate" in report
    assert f"{summary['threshold']['value']:.4f}" in report
    assert "pr_curve.png" in report
    # The fairness section must name the sensitive attributes.
    for attribute in trained_config.features.sensitive:
        assert f"`{attribute}`" in report


def test_promotion_happens_only_when_the_gate_passes(trained_config: Config) -> None:
    from income_mlops.models.registry import get_version_by_alias

    summary = run_evaluation(trained_config)
    if summary["quality_gate_passed"]:
        champion = get_version_by_alias(trained_config, trained_config.mlflow.champion_alias)
        assert str(champion.version) == summary["model_version"]
    else:
        with pytest.raises(Exception, match="alias"):
            get_version_by_alias(trained_config, trained_config.mlflow.champion_alias)


def test_baseline_is_fitted_on_train_only(trained_config: Config) -> None:
    from income_mlops.data.split import load_split

    train_frame = load_split(trained_config, "train")
    pipeline = fit_baseline(trained_config, train_frame)
    scaler = pipeline.named_steps["preprocess"].named_transformers_["numeric"].named_steps["scale"]
    age_index = list(trained_config.features.numeric).index("age")
    assert scaler.mean_[age_index] == pytest.approx(train_frame["age"].mean())


def test_evaluate_model_returns_probabilities_and_confusion(trained_config: Config) -> None:
    from income_mlops.data.split import load_split
    from income_mlops.features.build import split_features_target

    test_frame = load_split(trained_config, "test")
    features, target = split_features_target(test_frame, trained_config)
    pipeline = fit_baseline(trained_config, load_split(trained_config, "train"))

    evaluation, probabilities = evaluate_model("baseline", pipeline, features, target, 0.5)

    assert probabilities.shape == (len(features),)
    assert sum(evaluation.confusion.values()) == len(features)
    assert evaluation.threshold == 0.5
