"""Final evaluation and the quality gate.

The order of operations is the point of this module:

1. The decision **threshold is chosen on validation**, never on test.
2. **Test is then read once**, to measure the candidate and the logistic baseline with that
   frozen threshold.
3. The **quality gate** decides: if test PR-AUC does not beat the baseline by the configured
   margin, the run fails with a non-zero exit code and nothing is promoted. If it does, the
   `champion` alias moves to the candidate version.

Everything reported from test is descriptive — no choice anywhere in the project is made from
test numbers.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline

from income_mlops.config import Config, load_config, resolve_path
from income_mlops.data.split import load_split
from income_mlops.features.build import split_features_target
from income_mlops.logging_setup import get_logger, setup_logging
from income_mlops.models.baseline import build_logistic_pipeline
from income_mlops.models.metrics import PRIMARY_METRIC, compute_metrics, confusion_counts
from income_mlops.models.registry import get_version_by_alias, promote_to_champion
from income_mlops.models.tracking import setup_mlflow

logger = get_logger(__name__)

THRESHOLD_FILENAME = "threshold.json"
EVALUATION_FILENAME = "evaluation.json"


@dataclass(frozen=True)
class ThresholdChoice:
    """The decision threshold and the validation evidence behind it."""

    value: float
    strategy: str
    val_f1: float
    val_precision: float
    val_recall: float


@dataclass(frozen=True)
class ModelEvaluation:
    """Everything measured for one model on the test split."""

    name: str
    threshold: float
    metrics: dict[str, float]
    confusion: dict[str, int]


def select_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    strategy: str,
) -> ThresholdChoice:
    """Pick a decision threshold from validation predictions.

    Strategies:

    * ``max_f1`` — the threshold maximising F1 on the PR curve. The default: it balances the
      wasted-call cost against the lost-sale cost without needing a cost matrix the business
      has not supplied.
    * ``max_precision_recall_balance`` — the point where precision and recall are closest,
      useful when the two errors are treated as equally costly.
    * ``fixed_05`` — the naive 0.5 cut, kept as a reference.

    Args:
        y_true: Validation labels.
        y_prob: Validation probabilities for the positive class.
        strategy: One of the strategies above.

    Returns:
        The chosen threshold with its validation precision, recall and F1.

    Raises:
        ValueError: If the strategy is unknown.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns one more point than thresholds; drop the trailing point.
    precision, recall = precision[:-1], recall[:-1]

    if strategy == "fixed_05":
        value = 0.5
    elif strategy == "max_f1":
        f1_scores = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros_like(precision),
            where=(precision + recall) > 0,
        )
        value = float(thresholds[int(np.argmax(f1_scores))])
    elif strategy == "max_precision_recall_balance":
        value = float(thresholds[int(np.argmin(np.abs(precision - recall)))])
    else:
        msg = f"unknown threshold strategy '{strategy}'"
        raise ValueError(msg)

    at_threshold = compute_metrics(y_true, y_prob, threshold=value)
    choice = ThresholdChoice(
        value=float(value),
        strategy=strategy,
        val_f1=at_threshold["f1"],
        val_precision=at_threshold["precision"],
        val_recall=at_threshold["recall"],
    )
    logger.info(
        "Threshold %.4f chosen on validation by '%s' (f1 %.4f, precision %.4f, recall %.4f)",
        choice.value,
        strategy,
        choice.val_f1,
        choice.val_precision,
        choice.val_recall,
    )
    return choice


def evaluate_model(
    name: str,
    pipeline: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
    threshold: float,
) -> tuple[ModelEvaluation, np.ndarray]:
    """Measure one model on a split at a fixed threshold.

    Args:
        name: Label used in reports.
        pipeline: A fitted pipeline.
        features: Model inputs.
        target: Ground-truth labels.
        threshold: Decision threshold, already frozen on validation.

    Returns:
        The evaluation and the raw predicted probabilities.
    """
    probabilities = pipeline.predict_proba(features)[:, 1]
    labels = target.to_numpy()
    evaluation = ModelEvaluation(
        name=name,
        threshold=threshold,
        metrics=compute_metrics(labels, probabilities, threshold=threshold),
        confusion=confusion_counts(labels, probabilities, threshold=threshold),
    )
    logger.info(
        "%-20s test %s = %.4f (roc_auc %.4f, f1 %.4f, brier %.4f)",
        name,
        PRIMARY_METRIC,
        evaluation.metrics[PRIMARY_METRIC],
        evaluation.metrics["roc_auc"],
        evaluation.metrics["f1"],
        evaluation.metrics["brier"],
    )
    return evaluation, probabilities


def age_segments(ages: pd.Series, bins: tuple[int, ...]) -> pd.Series:
    """Bucket ages into the configured brackets.

    Args:
        ages: Raw ages.
        bins: Strictly increasing bin edges.

    Returns:
        A series of interval labels as strings.
    """
    return pd.cut(ages, list(bins)).astype(str)


def segment_metrics(
    frame: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    config: Config,
) -> pd.DataFrame:
    """Compute per-group precision, recall and predicted-positive rate.

    The sensitive attributes are not model inputs (see `docs/eda_summary.md`); they are kept
    precisely so the outcome can be measured per group rather than assumed fair by omission.

    Args:
        frame: The test split, including the sensitive columns.
        y_true: Test labels.
        y_prob: Test probabilities.
        threshold: The frozen decision threshold.
        config: Validated project configuration.

    Returns:
        One row per group with its size, positive rate and the three outcome rates.
    """
    groupings: dict[str, pd.Series] = {
        attribute: frame[attribute].astype(str) for attribute in config.features.sensitive
    }
    groupings["age_group"] = age_segments(frame["age"], config.evaluation.age_bins)

    rows: list[dict[str, Any]] = []
    for attribute, values in groupings.items():
        for group in sorted(values.dropna().unique()):
            # Groups come from `unique()`, so the mask always selects at least one row.
            mask = (values == group).to_numpy()
            metrics = compute_metrics(y_true[mask], y_prob[mask], threshold=threshold)
            rows.append(
                {
                    "attribute": attribute,
                    "group": group,
                    "n": int(mask.sum()),
                    "actual_positive_rate": float(y_true[mask].mean()),
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "predicted_positive_rate": metrics["predicted_positive_rate"],
                }
            )
    return pd.DataFrame(rows)


def max_group_gaps(segments: pd.DataFrame, min_size: int) -> pd.DataFrame:
    """Largest spread between groups of the same attribute.

    Groups smaller than ``min_size`` are excluded: a rate computed on a handful of rows is
    noise, and including it would overstate the disparity.

    Args:
        segments: Output of :func:`segment_metrics`.
        min_size: Minimum group size to be counted.

    Returns:
        One row per attribute with the max-min gap of each rate.
    """
    eligible = segments[segments["n"] >= min_size]
    rates = ["precision", "recall", "predicted_positive_rate"]
    grouped = eligible.groupby("attribute")
    gaps = (grouped[rates].max() - grouped[rates].min()).reset_index()
    gaps["groups_compared"] = grouped["group"].count().to_numpy()
    return gaps


def fit_baseline(config: Config, train: pd.DataFrame) -> Pipeline:
    """Fit the logistic baseline on the whole training split.

    Phase 3 only cross-validated it; the gate needs a single fitted model to score on test.

    Args:
        config: Validated project configuration.
        train: The training split.

    Returns:
        The fitted baseline pipeline.
    """
    features, target = split_features_target(train, config)
    return build_logistic_pipeline(config).fit(features, target)


def load_challenger(config: Config) -> tuple[Pipeline, str]:
    """Load the model currently aliased as challenger.

    Args:
        config: Validated project configuration.

    Returns:
        The fitted pipeline and its registry version.
    """
    alias = config.mlflow.challenger_alias
    version = get_version_by_alias(config, alias)
    uri = f"models:/{config.mlflow.registered_model_name}@{alias}"
    logger.info("Loading %s (version %s)", uri, version.version)
    pipeline: Pipeline = mlflow.sklearn.load_model(uri)
    return pipeline, str(version.version)


def passes_quality_gate(
    candidate: ModelEvaluation,
    baseline: ModelEvaluation,
    margin: float,
) -> bool:
    """Decide whether the candidate earns promotion.

    Args:
        candidate: The tuned model's test evaluation.
        baseline: The logistic baseline's test evaluation.
        margin: Required absolute PR-AUC improvement.

    Returns:
        True if the candidate beats the baseline by at least ``margin``.
    """
    improvement = candidate.metrics[PRIMARY_METRIC] - baseline.metrics[PRIMARY_METRIC]
    passed = improvement >= margin
    logger.info(
        "Quality gate: %s %.4f vs baseline %.4f -> improvement %+.4f (margin %.4f) -> %s",
        PRIMARY_METRIC,
        candidate.metrics[PRIMARY_METRIC],
        baseline.metrics[PRIMARY_METRIC],
        improvement,
        margin,
        "PASS" if passed else "FAIL",
    )
    return passed


def run_evaluation(config: Config) -> dict[str, Any]:
    """Select the threshold, evaluate on test, write the report and run the gate.

    Args:
        config: Validated project configuration.

    Returns:
        A summary dictionary, also written to `reports/evaluation.json`.
    """
    # Local imports keep the figure and report modules out of the import path of anything
    # that only needs the metrics (the API, for instance).
    from income_mlops.models.figures import build_all_figures
    from income_mlops.models.report import write_evaluation_report

    setup_mlflow(config, config.mlflow.training_experiment)
    challenger, version = load_challenger(config)

    train = load_split(config, "train")
    val = load_split(config, "val")
    val_features, val_target = split_features_target(val, config)

    # ---- Step 1: the threshold is decided on validation, for each model independently.
    val_probabilities = challenger.predict_proba(val_features)[:, 1]
    threshold = select_threshold(
        val_target.to_numpy(), val_probabilities, config.evaluation.threshold_strategy
    )

    baseline = fit_baseline(config, train)
    baseline_threshold = select_threshold(
        val_target.to_numpy(),
        baseline.predict_proba(val_features)[:, 1],
        config.evaluation.threshold_strategy,
    )

    # ---- Step 2: test is read exactly once, with both thresholds already frozen.
    test = load_split(config, "test")
    test_features, test_target = split_features_target(test, config)
    logger.info("Evaluating on %d held-out test rows (first and only use)", len(test))

    candidate_evaluation, candidate_probabilities = evaluate_model(
        "lightgbm", challenger, test_features, test_target, threshold.value
    )
    baseline_evaluation, baseline_probabilities = evaluate_model(
        "logistic_regression", baseline, test_features, test_target, baseline_threshold.value
    )

    segments = segment_metrics(
        test, test_target.to_numpy(), candidate_probabilities, threshold.value, config
    )
    gaps = max_group_gaps(segments, config.evaluation.min_segment_size)

    figures = build_all_figures(
        config=config,
        y_true=test_target.to_numpy(),
        candidate_probabilities=candidate_probabilities,
        baseline_probabilities=baseline_probabilities,
        pipeline=challenger,
        features=test_features,
        target=test_target,
    )

    # ---- Step 3: the gate.
    passed = passes_quality_gate(
        candidate_evaluation, baseline_evaluation, config.evaluation.pr_auc_margin
    )
    if passed:
        promote_to_champion(config, version)

    summary: dict[str, Any] = {
        "model_version": version,
        "threshold": asdict(threshold),
        "baseline_threshold": asdict(baseline_threshold),
        "candidate": asdict(candidate_evaluation),
        "baseline": asdict(baseline_evaluation),
        "pr_auc_margin": config.evaluation.pr_auc_margin,
        "quality_gate_passed": passed,
        "promoted_to": config.mlflow.champion_alias if passed else None,
        "test_rows": len(test),
    }

    artifacts_dir = resolve_path(config.paths.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / THRESHOLD_FILENAME).write_text(
        json.dumps(asdict(threshold), indent=2) + "\n", encoding="utf-8"
    )

    reports_dir = resolve_path(config.paths.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / EVALUATION_FILENAME).write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    write_evaluation_report(config, summary, segments, gaps, figures)

    with mlflow.start_run(run_name="evaluation"):
        mlflow.set_tags({"stage": "evaluation", "split": "test", "model_version": version})
        mlflow.log_metrics(
            {
                **{f"test_{k}": v for k, v in candidate_evaluation.metrics.items()},
                **{f"baseline_test_{k}": v for k, v in baseline_evaluation.metrics.items()},
                "decision_threshold": threshold.value,
                "quality_gate_passed": float(passed),
            }
        )
        for path in figures.values():
            mlflow.log_artifact(str(path))

    return summary


def main() -> None:
    """CLI entry point: evaluate and enforce the quality gate.

    Exits with status 1 when the gate fails, so `make evaluate` and CI stop the pipeline.
    """
    setup_logging()
    config = load_config()
    summary = run_evaluation(config)
    if not summary["quality_gate_passed"]:
        logger.error(
            "Quality gate FAILED: %s did not beat the baseline by %.4f. Nothing was promoted.",
            PRIMARY_METRIC,
            config.evaluation.pr_auc_margin,
        )
        raise SystemExit(1)
    logger.info(
        "Quality gate passed. Version %s promoted to '%s'. Report: %s",
        summary["model_version"],
        config.mlflow.champion_alias,
        Path(resolve_path(config.paths.reports_dir)) / "evaluation.md",
    )


if __name__ == "__main__":
    main()
