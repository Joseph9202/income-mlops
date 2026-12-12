"""Tests for the MLflow setup helper."""

from __future__ import annotations

from pathlib import Path

import mlflow
import pytest

from income_mlops.config import Config, project_root
from income_mlops.models.tracking import (
    log_dataset_context,
    resolve_tracking_uri,
    setup_mlflow,
)

# URI resolution is tested as a pure function: calling `setup_mlflow` with a remote URI would
# make MLflow actually dial the server and retry for minutes.


def test_relative_sqlite_uri_resolves_against_the_repo_root() -> None:
    """`make train` must write to the same mlflow.db whatever directory it is run from."""
    assert resolve_tracking_uri("sqlite:///mlflow.db") == (
        f"sqlite:///{project_root() / 'mlflow.db'}"
    )


def test_absolute_sqlite_uri_is_left_alone() -> None:
    absolute = "sqlite:////var/lib/mlflow/other.db"
    assert resolve_tracking_uri(absolute) == absolute


@pytest.mark.parametrize(
    "uri", ["http://localhost:5000", "https://mlflow.example.com", "postgresql://host/db"]
)
def test_non_sqlite_uris_are_passed_through(uri: str) -> None:
    assert resolve_tracking_uri(uri) == uri


def test_setup_returns_a_reusable_experiment_id(default_config: Config, tmp_path: Path) -> None:
    config = default_config.model_copy(
        update={
            "mlflow": default_config.mlflow.model_copy(
                update={"tracking_uri": f"sqlite:///{tmp_path / 'm.db'}"}
            )
        }
    )
    first = setup_mlflow(config, "reuse")
    second = setup_mlflow(config, "reuse")
    assert first == second


def test_dataset_context_records_provenance(default_config: Config, tmp_path: Path) -> None:
    config = default_config.model_copy(
        update={
            "mlflow": default_config.mlflow.model_copy(
                update={"tracking_uri": f"sqlite:///{tmp_path / 'm.db'}"}
            )
        }
    )
    setup_mlflow(config, "context")
    with mlflow.start_run() as run:
        log_dataset_context(config, extra={"estimator": "LGBMClassifier"})

    params = mlflow.MlflowClient().get_run(run.info.run_id).data.params
    assert params["seed"] == str(config.seed)
    assert params["openml_name"] == config.data.openml_name
    assert params["estimator"] == "LGBMClassifier"


@pytest.mark.parametrize("experiment", ["income-baselines", "income-training"])
def test_configured_experiments_can_be_created(
    default_config: Config, tmp_path: Path, experiment: str
) -> None:
    config = default_config.model_copy(
        update={
            "mlflow": default_config.mlflow.model_copy(
                update={"tracking_uri": f"sqlite:///{tmp_path / 'm.db'}"}
            )
        }
    )
    assert setup_mlflow(config, experiment)


def test_dataset_context_works_without_extra_params(default_config: Config, tmp_path: Path) -> None:
    config = default_config.model_copy(
        update={
            "mlflow": default_config.mlflow.model_copy(
                update={"tracking_uri": f"sqlite:///{tmp_path / 'm.db'}"}
            )
        }
    )
    setup_mlflow(config, "context-no-extra")
    with mlflow.start_run() as run:
        log_dataset_context(config)

    params = mlflow.MlflowClient().get_run(run.info.run_id).data.params
    assert params["seed"] == str(config.seed)
    assert "estimator" not in params
