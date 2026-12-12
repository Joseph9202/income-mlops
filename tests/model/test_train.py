"""Tests for tuning and training the main model.

Everything runs on small synthetic data with a tiny trial budget, against a throwaway MLflow
backend, so the suite stays offline and fast.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import optuna
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from income_mlops.config import Config
from income_mlops.data.split import load_split
from income_mlops.features.build import split_features_target
from income_mlops.models.metrics import PRIMARY_METRIC
from income_mlops.models.registry import get_version_by_alias
from income_mlops.models.train import (
    BASE_PARAMS,
    build_pipeline,
    cross_validated_pr_auc,
    fit_final_pipeline,
    suggest_params,
    train,
)
from tests.data.conftest import make_adult_frame


@pytest.fixture
def fast_config(default_config: Config, tmp_path: Path) -> Config:
    """Tiny search budget, small forest, throwaway MLflow backend and data directory."""
    return default_config.model_copy(
        update={
            "tuning": default_config.tuning.model_copy(
                update={"n_trials": 3, "cv_folds": 2, "pruning": False}
            ),
            "model": default_config.model.model_copy(
                update={"n_estimators": 30, "early_stopping_rounds": 5}
            ),
            "mlflow": default_config.mlflow.model_copy(
                update={"tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}"}
            ),
            "paths": default_config.paths.model_copy(
                update={"processed_dir": tmp_path / "processed"}
            ),
        }
    )


@pytest.fixture
def splits(fast_config: Config) -> dict[str, pd.DataFrame]:
    """Write small train/val/test parquets where the config expects them."""
    frames = {
        "train": make_adult_frame(n_rows=400, seed=1),
        "val": make_adult_frame(n_rows=150, seed=2),
        "test": make_adult_frame(n_rows=150, seed=3),
    }
    for name, frame in frames.items():
        path = fast_config.processed_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
    return frames


# --------------------------------------------------------------------------- search space


def test_suggest_params_stays_inside_the_declared_space(fast_config: Config) -> None:
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=fast_config.seed))
    trial = study.ask()
    params = suggest_params(trial, fast_config)

    assert 0.01 <= params["learning_rate"] <= 0.3
    assert 15 <= params["num_leaves"] <= 255
    assert 3 <= params["max_depth"] <= 12
    assert 0.5 <= params["subsample"] <= 1.0
    assert 0.5 <= params["colsample_bytree"] <= 1.0
    assert params["n_estimators"] == fast_config.model.n_estimators
    assert params["random_state"] == fast_config.seed


def test_suggest_params_is_reproducible_for_a_given_seed(fast_config: Config) -> None:
    def sample() -> dict[str, object]:
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=fast_config.seed))
        return suggest_params(study.ask(), fast_config)

    assert sample() == sample()


def test_base_params_force_a_binary_objective() -> None:
    assert BASE_PARAMS["objective"] == "binary"


# --------------------------------------------------------------------------- pipeline


def test_build_pipeline_wraps_the_shared_preprocessor(fast_config: Config) -> None:
    pipeline = build_pipeline(fast_config, {**BASE_PARAMS, "n_estimators": 10})
    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps) == ["preprocess", "model"]
    assert isinstance(pipeline.named_steps["model"], LGBMClassifier)


def test_predicted_probabilities_are_valid(
    fast_config: Config, splits: dict[str, pd.DataFrame]
) -> None:
    features, target = split_features_target(splits["train"], fast_config)
    pipeline = build_pipeline(fast_config, {**BASE_PARAMS, "n_estimators": 20, "random_state": 42})
    pipeline.fit(features, target)
    probabilities = pipeline.predict_proba(features)[:, 1]

    assert probabilities.shape == (len(features),)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))


def test_training_is_deterministic_for_a_given_seed(
    fast_config: Config, splits: dict[str, pd.DataFrame]
) -> None:
    features, target = split_features_target(splits["train"], fast_config)
    params = {**BASE_PARAMS, "n_estimators": 20, "random_state": fast_config.seed}

    first = build_pipeline(fast_config, params).fit(features, target).predict_proba(features)
    second = build_pipeline(fast_config, params).fit(features, target).predict_proba(features)
    np.testing.assert_array_equal(first, second)


# --------------------------------------------------------------------------- CV objective


def test_cross_validated_pr_auc_beats_the_no_skill_floor(
    fast_config: Config, splits: dict[str, pd.DataFrame]
) -> None:
    """With sensible hyperparameters, CV must beat the prevalence on data with real signal.

    Explicit parameters rather than a random `suggest_params` draw: the search space legitimately
    contains degenerate corners (e.g. `min_child_samples=200` on 400 rows cannot split at all),
    which score exactly the prevalence. That is a property of the space, not a bug to assert on.
    """
    features, target = split_features_target(splits["train"], fast_config)
    params = {
        **BASE_PARAMS,
        "n_estimators": 50,
        "learning_rate": 0.1,
        "num_leaves": 31,
        "min_child_samples": 10,
        "random_state": fast_config.seed,
    }
    study = optuna.create_study(direction="maximize")
    score = cross_validated_pr_auc(study.ask(), params, features, target, fast_config)

    assert 0.0 <= score <= 1.0
    assert score > float(target.mean())


def test_pruning_raises_trial_pruned(fast_config: Config, splits: dict[str, pd.DataFrame]) -> None:
    """A pruner that rejects everything must cut the trial short, not finish it."""

    class AlwaysPrune(optuna.pruners.BasePruner):
        def prune(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> bool:
            return True

    config = fast_config.model_copy(
        update={"tuning": fast_config.tuning.model_copy(update={"pruning": True})}
    )
    features, target = split_features_target(splits["train"], config)
    study = optuna.create_study(direction="maximize", pruner=AlwaysPrune())
    trial = study.ask()
    with pytest.raises(optuna.TrialPruned):
        cross_validated_pr_auc(trial, suggest_params(trial, config), features, target, config)


# --------------------------------------------------------------------------- final fit


def test_final_fit_uses_validation_only_for_early_stopping(
    fast_config: Config, splits: dict[str, pd.DataFrame]
) -> None:
    """The preprocessor must be fitted on train alone; val is only transformed."""
    train_features, train_target = split_features_target(splits["train"], fast_config)
    val_features, val_target = split_features_target(splits["val"], fast_config)

    pipeline = fit_final_pipeline(
        fast_config,
        {**BASE_PARAMS, "n_estimators": 30, "random_state": 42},
        train_features,
        train_target,
        val_features,
        val_target,
    )

    scaler = pipeline.named_steps["preprocess"].named_transformers_["numeric"].named_steps["scale"]
    age_index = list(fast_config.features.numeric).index("age")
    assert scaler.mean_[age_index] == pytest.approx(train_features["age"].mean())
    assert scaler.mean_[age_index] != pytest.approx(val_features["age"].mean())


def test_final_fit_stops_at_or_before_the_tree_budget(
    fast_config: Config, splits: dict[str, pd.DataFrame]
) -> None:
    train_features, train_target = split_features_target(splits["train"], fast_config)
    val_features, val_target = split_features_target(splits["val"], fast_config)
    pipeline = fit_final_pipeline(
        fast_config,
        {**BASE_PARAMS, "n_estimators": fast_config.model.n_estimators, "random_state": 42},
        train_features,
        train_target,
        val_features,
        val_target,
    )
    assert 0 < pipeline.named_steps["model"].best_iteration_ <= fast_config.model.n_estimators


# --------------------------------------------------------------------------- end to end


def test_train_logs_nested_runs_and_registers_a_challenger(
    fast_config: Config, splits: dict[str, pd.DataFrame]
) -> None:
    summary = train(fast_config)

    assert 0.0 <= summary["best_cv_score"] <= 1.0
    assert 0.0 <= summary["val_metrics"][PRIMARY_METRIC] <= 1.0

    runs = mlflow.search_runs(
        experiment_names=[fast_config.mlflow.training_experiment],
        output_format="list",
    )
    parents = [r for r in runs if r.data.tags.get("stage") == "training"]
    trials = [r for r in runs if r.data.tags.get("stage") == "tuning"]
    assert len(parents) == 1
    assert len(trials) == fast_config.tuning.n_trials
    # Every trial must be a child of the single parent run.
    parent_id = parents[0].info.run_id
    assert {r.data.tags["mlflow.parentRunId"] for r in trials} == {parent_id}

    challenger = get_version_by_alias(fast_config, fast_config.mlflow.challenger_alias)
    assert str(challenger.version) == summary["model_version"]


def test_train_does_not_read_the_test_split(
    fast_config: Config, splits: dict[str, pd.DataFrame], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test-set discipline, enforced mechanically rather than by convention."""
    original = load_split

    def guard(config: Config, split: str) -> pd.DataFrame:
        if split == "test":
            msg = "training must never load the test split"
            raise AssertionError(msg)
        return original(config, split)

    monkeypatch.setattr("income_mlops.models.train.load_split", guard)
    train(fast_config)


def test_pruned_trials_are_tagged_in_mlflow(
    fast_config: Config, splits: dict[str, pd.DataFrame], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pruned trial must still leave a record, marked as pruned rather than failed."""
    import mlflow

    from income_mlops.models.tracking import setup_mlflow
    from income_mlops.models.train import run_study

    class AlwaysPrune(optuna.pruners.BasePruner):
        def prune(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> bool:
            # Let the first trial complete so the study has a best value to report.
            return trial.number > 0

    create_study = optuna.create_study

    def with_aggressive_pruner(**kwargs: Any) -> optuna.Study:
        kwargs["pruner"] = AlwaysPrune()
        return create_study(**kwargs)

    monkeypatch.setattr(optuna, "create_study", with_aggressive_pruner)

    config = fast_config.model_copy(
        update={"tuning": fast_config.tuning.model_copy(update={"pruning": True, "n_trials": 3})}
    )
    features, target = split_features_target(splits["train"], config)

    setup_mlflow(config, "pruning-check")
    with mlflow.start_run(run_name="parent"):
        study = run_study(features, target, config)

    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    assert pruned, "expected at least one pruned trial"

    runs = mlflow.search_runs(experiment_names=["pruning-check"], output_format="list")
    tagged = [run for run in runs if run.data.tags.get("pruned") == "true"]
    assert len(tagged) == len(pruned)
