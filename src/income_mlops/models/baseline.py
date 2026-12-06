"""Baseline models, cross-validated on the training split.

Two baselines, for two different jobs:

* `DummyClassifier(strategy="prior")` is the floor. Its PR-AUC equals the positive-class
  prevalence (~0.239); anything that does not clearly beat it has learned nothing.
* `LogisticRegression` is the honest competitor. It is the model the main LightGBM has to beat
  in Phase 5 to justify its complexity, so it gets the same preprocessing and the same metrics.

Only `train` is touched here. Validation and test are untouched until Phases 4 and 5.
"""

from __future__ import annotations

from typing import Any

import mlflow
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from income_mlops.config import Config, load_config
from income_mlops.data.split import load_split
from income_mlops.features.build import build_preprocessor, split_features_target
from income_mlops.logging_setup import get_logger, setup_logging
from income_mlops.models.metrics import CV_SCORERS, PRIMARY_METRIC, summarise_cv_scores
from income_mlops.models.tracking import log_dataset_context, setup_mlflow

logger = get_logger(__name__)


def build_dummy_pipeline(config: Config) -> Pipeline:
    """The no-skill floor: predicts the training prevalence for everyone.

    Args:
        config: Validated project configuration.

    Returns:
        An unfitted pipeline.
    """
    return Pipeline(
        [
            ("preprocess", build_preprocessor(config)),
            ("model", DummyClassifier(strategy="prior", random_state=config.seed)),
        ]
    )


def build_logistic_pipeline(config: Config) -> Pipeline:
    """The linear baseline the main model must beat.

    `class_weight="balanced"` is deliberately *not* set: the metrics are ranking-based and the
    threshold is tuned separately in Phase 5, so reweighting would only distort calibration.

    Args:
        config: Validated project configuration.

    Returns:
        An unfitted pipeline.
    """
    return Pipeline(
        [
            ("preprocess", build_preprocessor(config)),
            (
                "model",
                LogisticRegression(
                    C=config.baseline.logistic_c,
                    max_iter=config.baseline.logistic_max_iter,
                    random_state=config.seed,
                ),
            ),
        ]
    )


def cross_validate_pipeline(
    pipeline: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
    config: Config,
) -> dict[str, float]:
    """Run stratified k-fold cross-validation and summarise the scores.

    The preprocessor is the pipeline's first step, so `cross_validate` refits it on each fold's
    training portion. No imputation median, scaler statistic or category list is ever computed
    from a fold's held-out data.

    Args:
        pipeline: Unfitted pipeline (preprocessor + estimator).
        features: Model inputs from the training split.
        target: Binary labels from the training split.
        config: Validated project configuration.

    Returns:
        Mean and standard deviation of every metric, plus the fit time.
    """
    splitter = StratifiedKFold(
        n_splits=config.baseline.cv_folds,
        shuffle=True,
        random_state=config.seed,
    )
    scores = cross_validate(
        pipeline,
        features,
        target,
        scoring=CV_SCORERS,
        cv=splitter,
        n_jobs=-1,
        return_train_score=False,
        error_score="raise",
    )
    summary = summarise_cv_scores(scores)
    summary["fit_seconds_mean"] = float(scores["fit_time"].mean())
    return summary


def _model_params(pipeline: Pipeline, config: Config) -> dict[str, Any]:
    """Collect the parameters worth recording for a baseline run."""
    estimator = pipeline.named_steps["model"]
    params: dict[str, Any] = {
        "estimator": type(estimator).__name__,
        "cv_folds": config.baseline.cv_folds,
    }
    if isinstance(estimator, LogisticRegression):
        params |= {"C": estimator.C, "max_iter": estimator.max_iter}
    if isinstance(estimator, DummyClassifier):
        params["strategy"] = estimator.strategy
    return params


def run_baselines(config: Config) -> dict[str, dict[str, float]]:
    """Cross-validate every baseline and log the results to MLflow.

    Args:
        config: Validated project configuration.

    Returns:
        A mapping of baseline name to its metric summary.
    """
    train = load_split(config, "train")
    features, target = split_features_target(train, config)
    logger.info(
        "Cross-validating baselines on %d training rows (prevalence %.4f)",
        len(features),
        float(target.mean()),
    )

    setup_mlflow(config, config.mlflow.baseline_experiment)
    pipelines = {
        "dummy": build_dummy_pipeline(config),
        "logistic_regression": build_logistic_pipeline(config),
    }

    results: dict[str, dict[str, float]] = {}
    for name, pipeline in pipelines.items():
        with mlflow.start_run(run_name=name):
            summary = cross_validate_pipeline(pipeline, features, target, config)
            log_dataset_context(config, extra=_model_params(pipeline, config))
            mlflow.set_tags({"stage": "baseline", "split": "train", "model": name})
            mlflow.log_metrics(summary)
            results[name] = summary
            logger.info(
                "%-20s %s = %.4f +/- %.4f  (roc_auc %.4f, f1 %.4f)",
                name,
                PRIMARY_METRIC,
                summary[f"{PRIMARY_METRIC}_mean"],
                summary[f"{PRIMARY_METRIC}_std"],
                summary["roc_auc_mean"],
                summary["f1_mean"],
            )
    return results


def main() -> None:
    """CLI entry point: cross-validate the baselines."""
    setup_logging()
    config = load_config()
    results = run_baselines(config)
    best = max(results, key=lambda name: results[name][f"{PRIMARY_METRIC}_mean"])
    logger.info(
        "Baseline to beat: %s with %s = %.4f",
        best,
        PRIMARY_METRIC,
        results[best][f"{PRIMARY_METRIC}_mean"],
    )


if __name__ == "__main__":
    main()
