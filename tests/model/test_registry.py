"""Tests for the MLflow Model Registry helpers."""

from __future__ import annotations

from pathlib import Path

import mlflow
import pytest
from mlflow.exceptions import MlflowException
from sklearn.dummy import DummyClassifier

from income_mlops.config import Config
from income_mlops.models.registry import (
    get_version_by_alias,
    promote_to_champion,
    register_challenger,
    register_model_version,
    set_alias,
)
from income_mlops.models.tracking import setup_mlflow


@pytest.fixture
def registry_config(default_config: Config, tmp_path: Path) -> Config:
    config = default_config.model_copy(
        update={
            "mlflow": default_config.mlflow.model_copy(
                update={"tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}"}
            )
        }
    )
    setup_mlflow(config, config.mlflow.training_experiment)
    return config


def _log_a_model() -> tuple[str, str]:
    """Log a trivial model and return its (model_uri, run_id).

    MLflow 3 stores logged models as first-class entities, so the URI returned by `log_model`
    is the only reliable registration source.
    """
    with mlflow.start_run() as run:
        info = mlflow.sklearn.log_model(
            DummyClassifier(strategy="prior").fit([[0], [1]], [0, 1]), name="model"
        )
        return str(info.model_uri), str(run.info.run_id)


def test_register_creates_the_model_on_first_use(registry_config: Config) -> None:
    version = register_model_version(registry_config, *_log_a_model())
    assert version == "1"
    names = [m.name for m in mlflow.MlflowClient().search_registered_models()]
    assert registry_config.mlflow.registered_model_name in names


def test_registering_twice_increments_the_version(registry_config: Config) -> None:
    assert register_model_version(registry_config, *_log_a_model()) == "1"
    assert register_model_version(registry_config, *_log_a_model()) == "2"


def test_register_challenger_sets_the_alias(registry_config: Config) -> None:
    version = register_challenger(registry_config, *_log_a_model())
    resolved = get_version_by_alias(registry_config, registry_config.mlflow.challenger_alias)
    assert str(resolved.version) == version
    assert registry_config.mlflow.challenger_alias in resolved.aliases


def test_champion_alias_moves_independently_of_challenger(registry_config: Config) -> None:
    """Promotion is an alias move: the two aliases can point at different versions."""
    first = register_challenger(registry_config, *_log_a_model())
    promote_to_champion(registry_config, first)
    second = register_challenger(registry_config, *_log_a_model())

    champion = get_version_by_alias(registry_config, registry_config.mlflow.champion_alias)
    challenger = get_version_by_alias(registry_config, registry_config.mlflow.challenger_alias)
    assert str(champion.version) == first
    assert str(challenger.version) == second


def test_promotion_can_be_rolled_back(registry_config: Config) -> None:
    first = register_challenger(registry_config, *_log_a_model())
    second = register_challenger(registry_config, *_log_a_model())
    promote_to_champion(registry_config, second)
    promote_to_champion(registry_config, first)  # roll back

    champion = get_version_by_alias(registry_config, registry_config.mlflow.champion_alias)
    assert str(champion.version) == first


def test_unknown_alias_raises(registry_config: Config) -> None:
    register_challenger(registry_config, *_log_a_model())
    with pytest.raises(MlflowException):
        get_version_by_alias(registry_config, "does-not-exist")


def test_set_alias_is_idempotent(registry_config: Config) -> None:
    version = register_model_version(registry_config, *_log_a_model())
    set_alias(registry_config, "champion", version)
    set_alias(registry_config, "champion", version)
    assert str(get_version_by_alias(registry_config, "champion").version) == version
