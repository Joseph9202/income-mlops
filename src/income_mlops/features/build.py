"""The shared preprocessor.

Every model in this project — the baselines, the tuned LightGBM, and the served artifact —
uses the *same* `ColumnTransformer`, built from the feature lists in the configuration. That is
what makes the Phase 5 comparison fair: the only thing that differs between models is the
estimator at the end of the pipeline.

The preprocessor is always the first step of a `Pipeline`, never fitted separately, so
cross-validation refits it on each fold's training data and no statistic leaks across folds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from income_mlops.config import Config
from income_mlops.logging_setup import get_logger

logger = get_logger(__name__)


def normalize_text_dtypes(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert pandas ``string`` columns to ``object`` with ``np.nan`` holes.

    Ingestion stores text as pandas ``string`` dtype, whose missing marker is ``pd.NA``.
    ``SimpleImputer`` detects gaps with ``X != X``, which raises
    ``TypeError: boolean value of NA is ambiguous`` on ``pd.NA`` (unlike ``np.nan``). This
    adapter sits at the head of the categorical branch so the data contract can keep the
    nullable ``string`` dtype while scikit-learn gets the representation it expects.

    Args:
        frame: Categorical columns, possibly with ``pd.NA``.

    Returns:
        The same columns as ``object`` dtype with ``np.nan`` for missing values.
    """
    return frame.astype(object).where(frame.notna(), np.nan)


def build_numeric_pipeline() -> Pipeline:
    """Median imputation followed by standardisation.

    The median is used rather than the mean because `capital_gain` and `capital_loss` are
    extremely skewed. Scaling is irrelevant for trees but required by logistic regression, and
    sharing one preprocessor keeps the comparison honest.
    """
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )


def build_categorical_pipeline(min_frequency: float) -> Pipeline:
    """Most-frequent imputation followed by one-hot encoding.

    Args:
        min_frequency: Categories below this share of rows are folded into a single
            ``infrequent`` level. 39 of 41 `native_country` values fall below 1 %.

    Returns:
        The categorical branch of the preprocessor.
    """
    return Pipeline(
        [
            (
                "normalize",
                FunctionTransformer(normalize_text_dtypes, feature_names_out="one-to-one"),
            ),
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "encode",
                OneHotEncoder(
                    # An unseen category at serving time must yield all-zeros, not an error.
                    handle_unknown="ignore",
                    min_frequency=min_frequency,
                    sparse_output=False,
                ),
            ),
        ]
    )


def build_preprocessor(config: Config) -> ColumnTransformer:
    """Build the shared feature preprocessor from the configuration.

    Args:
        config: Validated project configuration; `features.numeric` and `features.categorical`
            select the columns, `features.min_frequency` controls rare-category folding.

    Returns:
        An unfitted `ColumnTransformer`. Columns not listed are dropped, so excluded features
        (`fnlwgt`, `education`, `sex`, `race`) can never reach a model by accident.
    """
    features = config.features
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", build_numeric_pipeline(), list(features.numeric)),
            (
                "categorical",
                build_categorical_pipeline(features.min_frequency),
                list(features.categorical),
            ),
        ],
        # Anything not named above is dropped: excluded columns cannot leak into the model.
        remainder="drop",
        verbose_feature_names_out=False,
    )
    logger.info(
        "Built preprocessor: %d numeric + %d categorical features (min_frequency=%.3f)",
        len(features.numeric),
        len(features.categorical),
        features.min_frequency,
    )
    return preprocessor


def split_features_target(frame: pd.DataFrame, config: Config) -> tuple[pd.DataFrame, pd.Series]:
    """Separate model inputs from the target.

    Args:
        frame: A split loaded from `data/processed/`.
        config: Validated project configuration.

    Returns:
        A tuple of (features, target). The feature frame contains only the configured model
        features, in a stable order.

    Raises:
        KeyError: If a configured feature or the target is missing from the frame.
    """
    features = config.features
    missing = [
        column
        for column in (*features.model_features, features.target)
        if column not in frame.columns
    ]
    if missing:
        msg = f"columns missing from the data: {missing}"
        raise KeyError(msg)
    return frame.loc[:, list(features.model_features)], frame[features.target]
