"""Tests for the baseline models.

These run on small synthetic data with a reduced fold count, so they stay fast and need no
downloaded dataset. MLflow is redirected to a temporary SQLite file.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from income_mlops.config import Config
from income_mlops.features.build import split_features_target
from income_mlops.models.baseline import (
    build_dummy_pipeline,
    build_logistic_pipeline,
    cross_validate_pipeline,
    run_baselines,
)
from income_mlops.models.metrics import PRIMARY_METRIC
from tests.data.conftest import make_adult_frame


@pytest.fixture
def fast_config(default_config: Config, tmp_path: Path) -> Config:
    """The default config with 2 folds and a throwaway MLflow backend."""
    return default_config.model_copy(
        update={
            "baseline": default_config.baseline.model_copy(update={"cv_folds": 2}),
            "mlflow": default_config.mlflow.model_copy(
                update={"tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}"}
            ),
            "paths": default_config.paths.model_copy(
                update={"processed_dir": tmp_path / "processed"}
            ),
        }
    )


@pytest.fixture
def training_data(default_config: Config) -> tuple[pd.DataFrame, pd.Series]:
    return split_features_target(make_adult_frame(n_rows=400), default_config)


def test_dummy_pipeline_has_preprocessor_then_estimator(fast_config: Config) -> None:
    pipeline = build_dummy_pipeline(fast_config)
    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps) == ["preprocess", "model"]
    assert isinstance(pipeline.named_steps["model"], DummyClassifier)


def test_logistic_pipeline_uses_configured_hyperparameters(fast_config: Config) -> None:
    model = build_logistic_pipeline(fast_config).named_steps["model"]
    assert isinstance(model, LogisticRegression)
    assert fast_config.baseline.logistic_c == model.C
    assert model.max_iter == fast_config.baseline.logistic_max_iter
    assert model.random_state == fast_config.seed


def test_cross_validation_reports_mean_and_std_for_every_metric(
    fast_config: Config, training_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    features, target = training_data
    summary = cross_validate_pipeline(
        build_logistic_pipeline(fast_config), features, target, fast_config
    )
    for metric in ("pr_auc", "roc_auc", "f1", "precision", "recall", "brier"):
        assert f"{metric}_mean" in summary
        assert f"{metric}_std" in summary
        assert summary[f"{metric}_std"] >= 0.0
    assert 0.0 <= summary["pr_auc_mean"] <= 1.0


def test_cross_validation_is_reproducible(
    fast_config: Config, training_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    features, target = training_data
    first = cross_validate_pipeline(
        build_logistic_pipeline(fast_config), features, target, fast_config
    )
    second = cross_validate_pipeline(
        build_logistic_pipeline(fast_config), features, target, fast_config
    )
    assert first["pr_auc_mean"] == pytest.approx(second["pr_auc_mean"])


def test_dummy_scores_about_the_prevalence(
    fast_config: Config, training_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """The no-skill floor: PR-AUC of a prior-only model is the positive prevalence."""
    features, target = training_data
    summary = cross_validate_pipeline(
        build_dummy_pipeline(fast_config), features, target, fast_config
    )
    assert summary["pr_auc_mean"] == pytest.approx(float(target.mean()), abs=0.05)
    assert summary["roc_auc_mean"] == pytest.approx(0.5, abs=0.05)


def test_logistic_beats_the_dummy(
    fast_config: Config, training_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    features, target = training_data
    dummy = cross_validate_pipeline(
        build_dummy_pipeline(fast_config), features, target, fast_config
    )
    logistic = cross_validate_pipeline(
        build_logistic_pipeline(fast_config), features, target, fast_config
    )
    assert logistic[f"{PRIMARY_METRIC}_mean"] > dummy[f"{PRIMARY_METRIC}_mean"]


def test_run_baselines_logs_both_models_to_mlflow(fast_config: Config) -> None:
    import mlflow

    processed = fast_config.processed_path("train")
    processed.parent.mkdir(parents=True, exist_ok=True)
    make_adult_frame(n_rows=400).to_parquet(processed, index=False)

    results = run_baselines(fast_config)

    assert set(results) == {"dummy", "logistic_regression"}
    runs = mlflow.search_runs(
        experiment_names=[fast_config.mlflow.baseline_experiment],
        output_format="list",
    )
    assert len(runs) == 2
    logged = {run.data.tags["model"] for run in runs}
    assert logged == {"dummy", "logistic_regression"}
    for run in runs:
        assert f"{PRIMARY_METRIC}_mean" in run.data.metrics
        assert run.data.params["seed"] == str(fast_config.seed)
