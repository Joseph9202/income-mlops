"""Tune and train the main LightGBM model.

The search maximises mean PR-AUC across stratified CV folds on **train only**. Validation is
used once at the end, to measure the retrained model; test is not touched at all until Phase 5.

Pruning is done by hand — `optuna_integration` is not installed, and reporting the running mean
PR-AUC fold by fold prunes on exactly the quantity being optimised, which a per-iteration
LightGBM callback would not.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from mlflow.models import infer_signature
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from income_mlops.config import Config, load_config
from income_mlops.data.split import load_split
from income_mlops.features.build import build_preprocessor, split_features_target
from income_mlops.logging_setup import get_logger, setup_logging
from income_mlops.models.metrics import PRIMARY_METRIC, compute_metrics
from income_mlops.models.registry import register_challenger
from income_mlops.models.tracking import log_dataset_context, setup_mlflow

logger = get_logger(__name__)

#: Number of rows embedded in the logged model as an input example.
INPUT_EXAMPLE_ROWS = 3

#: Types `skops` must be told to trust when loading the serialised pipeline.
#:
#: MLflow 3 serialises scikit-learn models with `skops` rather than pickle. Unlike pickle,
#: skops does not execute arbitrary code on load: it refuses any type not explicitly trusted.
#: Declaring the list keeps that protection instead of falling back to pickle, and makes the
#: pipeline's non-standard contents auditable in one place.
SKOPS_TRUSTED_TYPES = [
    "collections.OrderedDict",
    # The project's own dtype adapter at the head of the categorical branch.
    "income_mlops.features.build.normalize_text_dtypes",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMClassifier",
    "numpy.dtype",
]

#: Fixed LightGBM settings that are not worth tuning for this dataset.
BASE_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "boosting_type": "gbdt",
    # LightGBM is chatty on small folds; the project logs through its own logger.
    "verbose": -1,
    "n_jobs": -1,
}


def suggest_params(trial: optuna.Trial, config: Config) -> dict[str, Any]:
    """Sample one hyperparameter configuration.

    The space covers the three things that matter for tabular gradient boosting: capacity
    (`num_leaves`, `min_child_samples`), regularisation (`reg_alpha`, `reg_lambda`, the sampling
    fractions) and the learning rate.

    Args:
        trial: The Optuna trial doing the sampling.
        config: Validated project configuration.

    Returns:
        Keyword arguments for `LGBMClassifier`.
    """
    return {
        **BASE_PARAMS,
        "n_estimators": config.model.n_estimators,
        "random_state": config.seed,
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 200, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "subsample_freq": trial.suggest_int("subsample_freq", 0, 7),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }


def build_pipeline(config: Config, params: dict[str, Any]) -> Pipeline:
    """Assemble the shared preprocessor with a LightGBM classifier.

    Args:
        config: Validated project configuration.
        params: Keyword arguments for `LGBMClassifier`.

    Returns:
        An unfitted pipeline.
    """
    return Pipeline(
        [
            ("preprocess", build_preprocessor(config)),
            ("model", LGBMClassifier(**params)),
        ]
    )


def cross_validated_pr_auc(
    trial: optuna.Trial,
    params: dict[str, Any],
    features: pd.DataFrame,
    target: pd.Series,
    config: Config,
) -> float:
    """Score one hyperparameter set with stratified CV, pruning unpromising trials early.

    After each fold the running mean PR-AUC is reported to Optuna. If the trial is already
    behind the median of completed trials at the same fold, it is abandoned instead of paying
    for the remaining folds.

    Args:
        trial: The active Optuna trial.
        params: `LGBMClassifier` keyword arguments.
        features: Model inputs from the training split.
        target: Binary labels from the training split.
        config: Validated project configuration.

    Returns:
        Mean PR-AUC across the folds.

    Raises:
        optuna.TrialPruned: If the trial is cut short.
    """
    splitter = StratifiedKFold(
        n_splits=config.tuning.cv_folds,
        shuffle=True,
        random_state=config.seed,
    )
    fold_scores: list[float] = []
    for fold, (train_index, valid_index) in enumerate(splitter.split(features, target)):
        pipeline = build_pipeline(config, params)
        pipeline.fit(features.iloc[train_index], target.iloc[train_index])
        probabilities = pipeline.predict_proba(features.iloc[valid_index])[:, 1]
        fold_scores.append(
            compute_metrics(target.iloc[valid_index].to_numpy(), probabilities)[PRIMARY_METRIC]
        )

        if config.tuning.pruning:
            trial.report(float(np.mean(fold_scores)), step=fold)
            if trial.should_prune():
                logger.debug("Trial %d pruned after fold %d", trial.number, fold)
                raise optuna.TrialPruned
    return float(np.mean(fold_scores))


def make_objective(
    features: pd.DataFrame,
    target: pd.Series,
    config: Config,
) -> Callable[[optuna.Trial], float]:
    """Build the Optuna objective, logging each trial as a nested MLflow run.

    Args:
        features: Model inputs from the training split.
        target: Binary labels from the training split.
        config: Validated project configuration.

    Returns:
        A callable suitable for `study.optimize`.
    """

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, config)
        with mlflow.start_run(run_name=f"trial-{trial.number:03d}", nested=True):
            mlflow.log_params(trial.params)
            mlflow.set_tags({"stage": "tuning", "trial_number": trial.number})
            try:
                score = cross_validated_pr_auc(trial, params, features, target, config)
            except optuna.TrialPruned:
                mlflow.set_tag("pruned", "true")
                raise
            mlflow.log_metric(f"cv_{PRIMARY_METRIC}_mean", score)
            return score

    return objective


def run_study(features: pd.DataFrame, target: pd.Series, config: Config) -> optuna.Study:
    """Run the hyperparameter search.

    Args:
        features: Model inputs from the training split.
        target: Binary labels from the training split.
        config: Validated project configuration.

    Returns:
        The completed study.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=config.seed),
        # Warm up on a few trials before pruning, so early trials set an honest median.
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=1)
        if config.tuning.pruning
        else optuna.pruners.NopPruner(),
        study_name=f"{config.mlflow.registered_model_name}-tuning",
    )
    study.optimize(
        make_objective(features, target, config),
        n_trials=config.tuning.n_trials,
        timeout=config.tuning.timeout_seconds,
        show_progress_bar=False,
    )
    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    logger.info(
        "Tuning done: %d trials (%d pruned). Best CV %s = %.4f",
        len(study.trials),
        len(pruned),
        PRIMARY_METRIC,
        study.best_value,
    )
    return study


def fit_final_pipeline(
    config: Config,
    params: dict[str, Any],
    train_features: pd.DataFrame,
    train_target: pd.Series,
    val_features: pd.DataFrame,
    val_target: pd.Series,
) -> Pipeline:
    """Refit the chosen configuration on all of train, early-stopping on validation.

    The preprocessor is **fitted on train only**; validation data is merely transformed, so no
    validation statistic enters the model. Validation is used for one decision — when to stop
    adding trees — which is what a validation split is for.

    The steps are assembled into a `Pipeline` afterwards rather than fitted through one, because
    LightGBM's `eval_set` has to be given already-transformed data.

    Args:
        config: Validated project configuration.
        params: `LGBMClassifier` keyword arguments.
        train_features: Training inputs.
        train_target: Training labels.
        val_features: Validation inputs.
        val_target: Validation labels.

    Returns:
        The fitted pipeline.
    """
    preprocessor = build_preprocessor(config)
    transformed_train = preprocessor.fit_transform(train_features)
    transformed_val = preprocessor.transform(val_features)

    model = LGBMClassifier(**params)
    model.fit(
        transformed_train,
        train_target,
        eval_set=[(transformed_val, val_target)],
        eval_metric="average_precision",
        callbacks=[
            lgb.early_stopping(config.model.early_stopping_rounds, verbose=False),
            lgb.log_evaluation(0),
        ],
    )
    logger.info(
        "Final fit: stopped at iteration %s of %d",
        model.best_iteration_,
        config.model.n_estimators,
    )
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def train(config: Config) -> dict[str, Any]:
    """Tune, retrain and register the main model.

    Args:
        config: Validated project configuration.

    Returns:
        A summary with the best parameters, validation metrics and the registered version.
    """
    train_frame = load_split(config, "train")
    val_frame = load_split(config, "val")
    train_features, train_target = split_features_target(train_frame, config)
    val_features, val_target = split_features_target(val_frame, config)
    logger.info(
        "Tuning on %d training rows with %d trials (%d-fold CV)",
        len(train_features),
        config.tuning.n_trials,
        config.tuning.cv_folds,
    )

    setup_mlflow(config, config.mlflow.training_experiment)
    with mlflow.start_run(run_name="lightgbm-tuning") as parent_run:
        study = run_study(train_features, train_target, config)
        best_params = {**BASE_PARAMS, **study.best_params}
        best_params["n_estimators"] = config.model.n_estimators
        best_params["random_state"] = config.seed

        pipeline = fit_final_pipeline(
            config, best_params, train_features, train_target, val_features, val_target
        )
        val_probabilities = pipeline.predict_proba(val_features)[:, 1]
        val_metrics = compute_metrics(val_target.to_numpy(), val_probabilities)

        log_dataset_context(
            config,
            extra={
                "estimator": "LGBMClassifier",
                "n_trials": config.tuning.n_trials,
                "cv_folds": config.tuning.cv_folds,
                "pruning": config.tuning.pruning,
                "best_iteration": pipeline.named_steps["model"].best_iteration_,
                **study.best_params,
            },
        )
        mlflow.set_tags({"stage": "training", "model": "lightgbm"})
        mlflow.log_metrics(
            {
                f"cv_{PRIMARY_METRIC}_mean": study.best_value,
                **{f"val_{name}": value for name, value in val_metrics.items()},
            }
        )

        signature = infer_signature(val_features, val_probabilities)
        model_info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=signature,
            input_example=val_features.head(INPUT_EXAMPLE_ROWS),
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
        version = register_challenger(config, model_info.model_uri, parent_run.info.run_id)

    logger.info(
        "Validation %s = %.4f (roc_auc %.4f, brier %.4f) | registered version %s as '%s'",
        PRIMARY_METRIC,
        val_metrics[PRIMARY_METRIC],
        val_metrics["roc_auc"],
        val_metrics["brier"],
        version,
        config.mlflow.challenger_alias,
    )
    return {
        "best_params": study.best_params,
        "best_cv_score": study.best_value,
        "val_metrics": val_metrics,
        "model_version": version,
        "run_id": parent_run.info.run_id,
    }


def main() -> None:
    """CLI entry point: tune and train the main model."""
    setup_logging()
    train(load_config())


if __name__ == "__main__":
    main()
