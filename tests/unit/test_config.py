"""Tests for the configuration layer.

These guard the three properties the rest of the project relies on: the shipped YAML files are
valid, the CI file is a genuinely reduced version of the default one, and an invalid file fails
loudly instead of falling back to defaults.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from income_mlops.config import Config, load_config, project_root, resolve_path
from tests.conftest import DEFAULT_CONFIG_FILE


@pytest.fixture
def raw_config() -> dict[str, Any]:
    """The default YAML parsed but not validated, as a mutable dict."""
    text = resolve_path(DEFAULT_CONFIG_FILE).read_text(encoding="utf-8")
    parsed: dict[str, Any] = yaml.safe_load(text)
    return parsed


def _write(tmp_path: Path, payload: dict[str, Any]) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_default_config_is_valid(default_config: Config) -> None:
    assert default_config.seed == 42
    assert default_config.features.target == "income"
    assert default_config.mlflow.tracking_uri == "sqlite:///mlflow.db"
    assert default_config.mlflow.champion_alias == "champion"


def test_split_sizes_sum_to_one(default_config: Config) -> None:
    split = default_config.split
    assert split.train_size + split.val_size + split.test_size == pytest.approx(1.0)


def test_ci_config_is_reduced(default_config: Config, ci_config: Config) -> None:
    assert ci_config.seed == default_config.seed
    assert ci_config.data.sample_rows is not None
    assert default_config.data.sample_rows is None
    assert ci_config.tuning.n_trials < default_config.tuning.n_trials
    assert ci_config.baseline.cv_folds < default_config.baseline.cv_folds


def test_ci_config_does_not_relax_the_quality_gate(
    default_config: Config, ci_config: Config
) -> None:
    """CI may run smaller, never to a weaker standard.

    The CI config originally sampled 3 000 rows and capped the trees at 100 estimators, which
    made LightGBM lose to logistic regression on test; the gate was then set to a 0.0 margin to
    paper over it, which turned the pipeline's one quality assertion into a tautology. The
    sample grew instead, so the margin can match production's.
    """
    assert ci_config.evaluation.pr_auc_margin >= default_config.evaluation.pr_auc_margin
    assert ci_config.evaluation.threshold_strategy == default_config.evaluation.threshold_strategy


def test_ci_config_keeps_the_feature_decisions(default_config: Config, ci_config: Config) -> None:
    """Features are a modelling decision, so they must be identical in both configs."""
    assert ci_config.features == default_config.features


def test_ci_config_keeps_the_same_structure(default_config: Config, ci_config: Config) -> None:
    """A reduced config must not drift structurally from the default one."""
    assert set(ci_config.model_dump()) == set(default_config.model_dump())


def test_unknown_key_is_rejected(tmp_path: Path, raw_config: dict[str, Any]) -> None:
    payload = copy.deepcopy(raw_config)
    payload["unexpected_key"] = 1
    with pytest.raises(ValidationError, match="unexpected_key"):
        load_config(_write(tmp_path, payload))


def test_invalid_split_sizes_are_rejected(tmp_path: Path, raw_config: dict[str, Any]) -> None:
    payload = copy.deepcopy(raw_config)
    payload["split"] |= {"train_size": 0.7, "val_size": 0.2, "test_size": 0.2}
    with pytest.raises(ValidationError, match=r"must sum to 1\.0"):
        load_config(_write(tmp_path, payload))


def test_psi_thresholds_must_be_ordered(tmp_path: Path, raw_config: dict[str, Any]) -> None:
    payload = copy.deepcopy(raw_config)
    payload["monitoring"] |= {"psi_watch_threshold": 0.3, "psi_drift_threshold": 0.25}
    with pytest.raises(ValidationError, match="must be lower than"):
        load_config(_write(tmp_path, payload))


def test_env_variable_overrides_default_path(
    tmp_path: Path, raw_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = copy.deepcopy(raw_config)
    payload["seed"] = 7
    monkeypatch.setenv("INCOME_MLOPS_CONFIG", str(_write(tmp_path, payload)))
    assert load_config().seed == 7


def test_explicit_path_wins_over_env_variable(
    tmp_path: Path, raw_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = copy.deepcopy(raw_config)
    payload["seed"] = 7
    monkeypatch.setenv("INCOME_MLOPS_CONFIG", str(_write(tmp_path, payload)))
    assert load_config(DEFAULT_CONFIG_FILE).seed == 42


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")


def test_config_is_immutable(default_config: Config) -> None:
    with pytest.raises(ValidationError):
        default_config.seed = 1  # type: ignore[misc]


def test_paths_resolve_against_repo_root(default_config: Config) -> None:
    assert default_config.raw_data_path.is_absolute()
    assert default_config.raw_data_path.parent == project_root() / default_config.paths.raw_dir
    assert default_config.processed_path("train").name == "train.parquet"


def test_model_features_concatenates_numeric_then_categorical(
    tmp_path: Path, raw_config: dict[str, Any]
) -> None:
    payload = copy.deepcopy(raw_config)
    payload["features"] |= {"numeric": ["age"], "categorical": ["workclass"]}
    config = load_config(_write(tmp_path, payload))
    assert config.features.model_features == ("age", "workclass")


@pytest.mark.parametrize(
    "bad_bins",
    [
        [16, 25, 25, 90],  # not strictly increasing
        [90, 25, 16],  # decreasing
        [40],  # a single edge defines no bin
    ],
)
def test_invalid_age_bins_are_rejected(
    tmp_path: Path, raw_config: dict[str, Any], bad_bins: list[int]
) -> None:
    payload = copy.deepcopy(raw_config)
    payload["evaluation"]["age_bins"] = bad_bins
    with pytest.raises(ValidationError, match="strictly increasing"):
        load_config(_write(tmp_path, payload))


def test_valid_age_bins_are_accepted(tmp_path: Path, raw_config: dict[str, Any]) -> None:
    payload = copy.deepcopy(raw_config)
    payload["evaluation"]["age_bins"] = [16, 40, 90]
    assert load_config(_write(tmp_path, payload)).evaluation.age_bins == (16, 40, 90)
