"""Synthetic data fixtures.

Everything here is generated in memory so the data and model tests never hit the network.
The frames deliberately mirror the real dataset's dtypes after ingestion: text columns as
pandas ``string`` (nullable), numerics as ``int64``, target as ``int8``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from income_mlops.data.schema import (
    EDUCATION_CATEGORIES,
    MARITAL_STATUS_CATEGORIES,
    OCCUPATION_CATEGORIES,
    RACE_CATEGORIES,
    RELATIONSHIP_CATEGORIES,
    SEX_CATEGORIES,
    TARGET_COLUMN,
    WORKCLASS_CATEGORIES,
)

#: Education level index, used to keep `education` and `education_num` consistent.
_EDUCATION_NUM = {name: index + 1 for index, name in enumerate(EDUCATION_CATEGORIES)}

#: Columns stored as pandas `string` after ingestion.
TEXT_COLUMNS = (
    "workclass",
    "education",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native_country",
)


def make_adult_frame(n_rows: int = 200, *, seed: int = 42) -> pd.DataFrame:
    """Build a synthetic frame that satisfies the adult data contract.

    The target depends on `education_num` and `hours_per_week`, so a model trained on this
    frame can actually learn something and metrics are not degenerate.

    Args:
        n_rows: Number of rows to generate.
        seed: Seed for the random generator.

    Returns:
        A frame with the same columns and dtypes as the ingested dataset.
    """
    rng = np.random.default_rng(seed)
    education = rng.choice(EDUCATION_CATEGORIES, size=n_rows)
    hours = rng.integers(1, 100, size=n_rows)
    age = rng.integers(17, 91, size=n_rows)
    capital_gain = rng.integers(0, 5_000, size=n_rows)
    education_num = np.array([_EDUCATION_NUM[level] for level in education])

    # The signal deliberately mirrors the two properties the real dataset showed in Phase 2:
    # a monotonic education effect that a linear model handles, plus an inverted-U age effect
    # and a threshold effect on capital gains that it cannot. Without the non-linear terms,
    # logistic regression is near-optimal on this fixture and a tree can never win, which would
    # make every quality-gate test vacuous.
    age_effect = -0.004 * (age - 48.0) ** 2 + 2.0
    gain_effect = 1.5 * (capital_gain > 3_000)
    score = (
        0.18 * education_num
        + 0.03 * hours
        + age_effect
        + gain_effect
        + rng.normal(0, 0.5, size=n_rows)
    )
    target = (score > np.quantile(score, 0.75)).astype("int8")

    frame = pd.DataFrame(
        {
            "age": age,
            "workclass": rng.choice(WORKCLASS_CATEGORIES, size=n_rows),
            "fnlwgt": rng.integers(12_000, 1_000_000, size=n_rows),
            "education": education,
            "education_num": education_num,
            "marital_status": rng.choice(MARITAL_STATUS_CATEGORIES, size=n_rows),
            "occupation": rng.choice(OCCUPATION_CATEGORIES, size=n_rows),
            "relationship": rng.choice(RELATIONSHIP_CATEGORIES, size=n_rows),
            "race": rng.choice(RACE_CATEGORIES, size=n_rows),
            "sex": rng.choice(SEX_CATEGORIES, size=n_rows),
            "capital_gain": capital_gain,
            "capital_loss": rng.integers(0, 2_000, size=n_rows),
            "hours_per_week": hours,
            "native_country": rng.choice(("United-States", "Mexico", "India"), size=n_rows),
            TARGET_COLUMN: target,
        }
    )
    for column in TEXT_COLUMNS:
        frame[column] = frame[column].astype("string")

    # Mirror the real dataset's missingness in the three nullable columns.
    for column in ("workclass", "occupation", "native_country"):
        missing = rng.random(n_rows) < 0.05
        frame.loc[missing, column] = pd.NA
    return frame


@pytest.fixture
def adult_frame() -> pd.DataFrame:
    """A small synthetic frame that passes the data contract."""
    return make_adult_frame()
