"""Tests tying the configured feature lists to the data contract.

The EDA decisions live in YAML, which nothing would otherwise check. These tests make the
pandera schema the source of truth: if an upstream column appears or disappears, or if a
sensitive attribute is accidentally promoted to a model input, the suite fails.
"""

from __future__ import annotations

import pytest

from income_mlops.config import Config
from income_mlops.data.schema import ADULT_SCHEMA, TARGET_COLUMN

SCHEMA_COLUMNS = frozenset(ADULT_SCHEMA.columns)


def test_feature_lists_are_not_empty(default_config: Config) -> None:
    features = default_config.features
    assert features.numeric, "Phase 2 must fill the numeric feature list"
    assert features.categorical
    assert features.excluded
    assert features.sensitive


def test_every_dataset_column_is_classified(default_config: Config) -> None:
    """No column may be silently ignored: each is a feature, excluded, or the target."""
    features = default_config.features
    classified = set(features.model_features) | set(features.excluded) | {features.target}
    assert classified == SCHEMA_COLUMNS


def test_feature_lists_are_disjoint(default_config: Config) -> None:
    features = default_config.features
    assert not set(features.numeric) & set(features.categorical)
    assert not set(features.numeric) & set(features.excluded)
    assert not set(features.categorical) & set(features.excluded)


def test_target_is_never_a_feature(default_config: Config) -> None:
    features = default_config.features
    assert features.target == TARGET_COLUMN
    assert features.target not in features.model_features


def test_sensitive_attributes_are_excluded_from_the_model(default_config: Config) -> None:
    """The fairness decision: sensitive attributes are measured, never used as inputs."""
    features = default_config.features
    assert set(features.sensitive) <= set(features.excluded)
    assert not set(features.sensitive) & set(features.model_features)


@pytest.mark.parametrize("column", ["sex", "race"])
def test_sex_and_race_are_sensitive(default_config: Config, column: str) -> None:
    assert column in default_config.features.sensitive


def test_survey_weight_and_redundant_column_are_excluded(default_config: Config) -> None:
    """fnlwgt is a sampling weight; education is a 1:1 duplicate of education_num."""
    excluded = set(default_config.features.excluded)
    assert "fnlwgt" in excluded
    assert "education" in excluded
    assert "education_num" in default_config.features.numeric


def test_numeric_features_are_numeric_in_the_contract(default_config: Config) -> None:
    for column in default_config.features.numeric:
        assert ADULT_SCHEMA.columns[column].dtype.type.kind in "iuf", column


def test_categorical_features_are_text_in_the_contract(default_config: Config) -> None:
    for column in default_config.features.categorical:
        assert ADULT_SCHEMA.columns[column].dtype.type.kind in "OU", column


def test_min_frequency_folds_the_native_country_tail(default_config: Config) -> None:
    """39 of 41 native_country categories sit below 1% of the training rows."""
    assert 0.0 < default_config.features.min_frequency <= 0.05


def test_ci_and_default_configs_share_the_same_features(
    default_config: Config, ci_config: Config
) -> None:
    """Feature decisions must not differ between CI and production runs."""
    assert ci_config.features == default_config.features
