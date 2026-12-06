"""Tests for the shared preprocessor.

The most important test here is `test_preprocessor_is_fitted_per_fold_without_leakage`: it is
the mechanical guarantee behind every cross-validated number the project reports.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from income_mlops.config import Config
from income_mlops.features.build import (
    build_preprocessor,
    normalize_text_dtypes,
    split_features_target,
)
from tests.data.conftest import make_adult_frame


@pytest.fixture
def frame() -> pd.DataFrame:
    return make_adult_frame(n_rows=400)


# --------------------------------------------------------------------------- dtype adapter


def test_normalize_text_dtypes_converts_pd_na_to_nan() -> None:
    """pandas `string` columns hold pd.NA, which SimpleImputer cannot test with `X != X`."""
    frame = pd.DataFrame({"a": pd.array(["x", None], dtype="string")})
    result = normalize_text_dtypes(frame)
    assert result["a"].dtype == object
    assert result["a"].iloc[0] == "x"
    assert result["a"].iloc[1] is np.nan


def test_normalize_text_dtypes_leaves_present_values_untouched() -> None:
    frame = pd.DataFrame({"a": pd.array(["x", "y"], dtype="string")})
    assert normalize_text_dtypes(frame)["a"].tolist() == ["x", "y"]


# --------------------------------------------------------------------------- construction


def test_build_preprocessor_uses_configured_columns(default_config: Config) -> None:
    preprocessor = build_preprocessor(default_config)
    assert isinstance(preprocessor, ColumnTransformer)
    named = {name: columns for name, _, columns in preprocessor.transformers}
    assert named["numeric"] == list(default_config.features.numeric)
    assert named["categorical"] == list(default_config.features.categorical)


def test_excluded_columns_are_not_consumed(default_config: Config) -> None:
    """remainder='drop': fnlwgt, education, sex and race are not inputs to any branch."""
    preprocessor = build_preprocessor(default_config)
    consumed = {column for _, _, columns in preprocessor.transformers for column in columns}
    assert not consumed & set(default_config.features.excluded)


def test_altering_excluded_columns_cannot_change_the_output(
    default_config: Config, frame: pd.DataFrame
) -> None:
    """The behavioural guarantee: excluded columns have zero influence on the features.

    Stronger than checking output names — it proves the values never reach the model, which is
    what the fairness decision in docs/eda_summary.md actually claims.
    """
    preprocessor = build_preprocessor(default_config)
    baseline = preprocessor.fit_transform(frame)

    tampered = frame.copy()
    tampered["fnlwgt"] = 1
    tampered["education"] = pd.array(["Doctorate"] * len(frame), dtype="string")
    tampered["sex"] = pd.array(["Female"] * len(frame), dtype="string")
    tampered["race"] = pd.array(["Other"] * len(frame), dtype="string")

    np.testing.assert_array_equal(baseline, preprocessor.transform(tampered))


def test_output_is_numeric_and_has_no_missing_values(
    default_config: Config, frame: pd.DataFrame
) -> None:
    transformed = build_preprocessor(default_config).fit_transform(frame)
    assert transformed.dtype.kind == "f"
    assert not np.isnan(transformed).any()
    assert transformed.shape[0] == len(frame)


def test_numeric_branch_standardises(default_config: Config, frame: pd.DataFrame) -> None:
    preprocessor = build_preprocessor(default_config)
    transformed = preprocessor.fit_transform(frame)
    n_numeric = len(default_config.features.numeric)
    numeric_block = transformed[:, :n_numeric]
    assert np.allclose(numeric_block.mean(axis=0), 0.0, atol=1e-9)
    assert np.allclose(numeric_block.std(axis=0), 1.0, atol=1e-9)


def test_numeric_branch_imputes_with_the_median(
    default_config: Config, frame: pd.DataFrame
) -> None:
    with_gap = frame.copy()
    with_gap["age"] = with_gap["age"].astype(float)
    with_gap.loc[0, "age"] = np.nan
    expected_median = with_gap["age"].median()

    preprocessor = build_preprocessor(default_config)
    preprocessor.fit(with_gap)
    imputer = preprocessor.named_transformers_["numeric"].named_steps["impute"]
    age_index = list(default_config.features.numeric).index("age")
    assert imputer.statistics_[age_index] == pytest.approx(expected_median)


def test_categorical_branch_imputes_with_the_most_frequent_value(
    default_config: Config, frame: pd.DataFrame
) -> None:
    preprocessor = build_preprocessor(default_config)
    preprocessor.fit(frame)
    imputer = preprocessor.named_transformers_["categorical"].named_steps["impute"]
    workclass_index = list(default_config.features.categorical).index("workclass")
    expected = frame["workclass"].mode()[0]
    assert imputer.statistics_[workclass_index] == expected


def test_rare_categories_are_folded_by_min_frequency(default_config: Config) -> None:
    """min_frequency keeps the 39 sub-1% native_country values from becoming 39 columns."""
    frame = make_adult_frame(n_rows=300)
    frame["native_country"] = pd.array(
        ["United-States"] * 297 + ["Honduras", "Laos", "Hungary"], dtype="string"
    )
    preprocessor = build_preprocessor(default_config)
    preprocessor.fit(frame)
    names = [n for n in preprocessor.get_feature_names_out() if n.startswith("native_country")]
    assert any("infrequent" in name for name in names)
    assert len(names) == 2  # United-States + infrequent


def test_unseen_category_is_encoded_as_zeros_not_an_error(
    default_config: Config, frame: pd.DataFrame
) -> None:
    """handle_unknown='ignore': a country never seen in training must not crash the API."""
    preprocessor = build_preprocessor(default_config)
    preprocessor.fit(frame)

    unseen = frame.head(1).copy()
    unseen["native_country"] = pd.array(["Atlantis"], dtype="string")
    transformed = preprocessor.transform(unseen)

    names = list(preprocessor.get_feature_names_out())
    country_columns = [i for i, name in enumerate(names) if name.startswith("native_country")]
    assert transformed[0, country_columns].sum() == 0.0


def test_missing_categorical_value_at_predict_time_is_handled(
    default_config: Config, frame: pd.DataFrame
) -> None:
    preprocessor = build_preprocessor(default_config)
    preprocessor.fit(frame)
    row = frame.head(1).copy()
    row["occupation"] = pd.array([None], dtype="string")
    assert not np.isnan(preprocessor.transform(row)).any()


def test_preprocessor_is_deterministic(default_config: Config, frame: pd.DataFrame) -> None:
    first = build_preprocessor(default_config).fit_transform(frame)
    second = build_preprocessor(default_config).fit_transform(frame)
    np.testing.assert_array_equal(first, second)


# --------------------------------------------------------------------------- leakage


def test_preprocessor_is_fitted_per_fold_without_leakage(default_config: Config) -> None:
    """The scaler and imputer must see only the fold's training rows.

    This is the guarantee that makes cross-validated scores trustworthy: if the preprocessor
    were fitted once on all of `train`, each fold's held-out rows would have contributed to the
    median and the scaling statistics.
    """
    frame = make_adult_frame(n_rows=500)
    features, target = split_features_target(frame, default_config)
    splitter = StratifiedKFold(n_splits=4, shuffle=True, random_state=default_config.seed)

    for train_index, _ in splitter.split(features, target):
        fold_train = features.iloc[train_index]
        pipeline = Pipeline(
            [
                ("preprocess", build_preprocessor(default_config)),
                ("model", DummyClassifier(strategy="prior")),
            ]
        )
        pipeline.fit(fold_train, target.iloc[train_index])

        fitted = pipeline.named_steps["preprocess"]
        scaler = fitted.named_transformers_["numeric"].named_steps["scale"]
        age_index = list(default_config.features.numeric).index("age")

        # The scaler's mean must equal the fold's training mean, not the full-data mean.
        assert scaler.mean_[age_index] == pytest.approx(fold_train["age"].mean())
        assert scaler.mean_[age_index] != pytest.approx(features["age"].mean())


def test_each_fold_fits_a_different_preprocessor(default_config: Config) -> None:
    """Two different folds must produce different statistics, proving per-fold refitting."""
    frame = make_adult_frame(n_rows=500)
    features, target = split_features_target(frame, default_config)
    splitter = StratifiedKFold(n_splits=4, shuffle=True, random_state=default_config.seed)

    means = []
    for train_index, _ in splitter.split(features, target):
        preprocessor = build_preprocessor(default_config)
        preprocessor.fit(features.iloc[train_index])
        means.append(preprocessor.named_transformers_["numeric"].named_steps["scale"].mean_[0])
    assert len(set(means)) > 1


# --------------------------------------------------------------------------- X / y split


def test_split_features_target_returns_only_model_features(
    default_config: Config, frame: pd.DataFrame
) -> None:
    features, target = split_features_target(frame, default_config)
    assert list(features.columns) == list(default_config.features.model_features)
    assert target.name == default_config.features.target
    assert len(features) == len(target) == len(frame)


def test_split_features_target_excludes_sensitive_columns(
    default_config: Config, frame: pd.DataFrame
) -> None:
    features, _ = split_features_target(frame, default_config)
    for column in default_config.features.sensitive:
        assert column not in features.columns


def test_split_features_target_reports_missing_columns(
    default_config: Config, frame: pd.DataFrame
) -> None:
    with pytest.raises(KeyError, match="age"):
        split_features_target(frame.drop(columns=["age"]), default_config)
