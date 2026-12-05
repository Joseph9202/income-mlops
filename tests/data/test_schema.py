"""Tests for the pandera data contract.

The contract is only useful if it rejects broken data, so every corruption below is built on
purpose from a valid frame, changing exactly one thing.
"""

from __future__ import annotations

import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from income_mlops.data.schema import (
    ADULT_SCHEMA,
    NULLABLE_COLUMNS,
    TARGET_COLUMN,
    validate_frame,
)


def test_valid_frame_passes(adult_frame: pd.DataFrame) -> None:
    validated = validate_frame(adult_frame, name="synthetic")
    assert len(validated) == len(adult_frame)
    assert set(validated.columns) == set(adult_frame.columns)


def test_validation_coerces_target_to_int(adult_frame: pd.DataFrame) -> None:
    frame = adult_frame.assign(**{TARGET_COLUMN: adult_frame[TARGET_COLUMN].astype("int64")})
    assert validate_frame(frame)[TARGET_COLUMN].dtype.kind == "i"


def test_nullable_columns_accept_missing_values(adult_frame: pd.DataFrame) -> None:
    frame = adult_frame.copy()
    for column in NULLABLE_COLUMNS:
        frame[column] = pd.NA
    validate_frame(frame)


@pytest.mark.parametrize(
    ("column", "bad_value"),
    [
        ("age", 16),  # below legal working age
        ("age", 120),  # above the dataset's top-coded maximum
        ("education_num", 0),
        ("education_num", 17),
        ("hours_per_week", 0),
        ("hours_per_week", 200),
        ("capital_gain", -1),
        ("capital_loss", -5),
        ("fnlwgt", 0),
    ],
)
def test_out_of_range_numeric_is_rejected(
    adult_frame: pd.DataFrame, column: str, bad_value: int
) -> None:
    frame = adult_frame.copy()
    frame.loc[0, column] = bad_value
    with pytest.raises(SchemaErrors):
        validate_frame(frame)


@pytest.mark.parametrize(
    "column",
    ["workclass", "education", "marital_status", "occupation", "relationship", "race", "sex"],
)
def test_unknown_category_is_rejected(adult_frame: pd.DataFrame, column: str) -> None:
    frame = adult_frame.copy()
    frame.loc[0, column] = "Not-A-Real-Category"
    with pytest.raises(SchemaErrors):
        validate_frame(frame)


def test_legacy_question_mark_is_rejected(adult_frame: pd.DataFrame) -> None:
    """An un-normalised '?' must not sneak in as a category."""
    frame = adult_frame.copy()
    frame.loc[0, "workclass"] = "?"
    with pytest.raises(SchemaErrors):
        validate_frame(frame)


@pytest.mark.parametrize("bad_target", [2, -1, 99])
def test_non_binary_target_is_rejected(adult_frame: pd.DataFrame, bad_target: int) -> None:
    frame = adult_frame.copy()
    frame.loc[0, TARGET_COLUMN] = bad_target
    with pytest.raises(SchemaErrors):
        validate_frame(frame)


def test_missing_target_is_rejected(adult_frame: pd.DataFrame) -> None:
    frame = adult_frame.copy()
    frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype("Int8")
    frame.loc[0, TARGET_COLUMN] = pd.NA
    with pytest.raises(SchemaErrors):
        validate_frame(frame)


@pytest.mark.parametrize("column", ["age", "education", "sex", TARGET_COLUMN])
def test_missing_value_in_non_nullable_column_is_rejected(
    adult_frame: pd.DataFrame, column: str
) -> None:
    frame = adult_frame.copy()
    frame[column] = frame[column].astype("object")
    frame.loc[0, column] = None
    with pytest.raises(SchemaErrors):
        validate_frame(frame)


def test_dropped_column_is_rejected(adult_frame: pd.DataFrame) -> None:
    with pytest.raises(SchemaErrors):
        validate_frame(adult_frame.drop(columns=["age"]))


def test_unexpected_extra_column_is_rejected(adult_frame: pd.DataFrame) -> None:
    """strict=True: an upstream schema change must be an explicit decision."""
    with pytest.raises(SchemaErrors):
        validate_frame(adult_frame.assign(surprise_column=1))


def test_non_numeric_value_in_numeric_column_is_rejected(adult_frame: pd.DataFrame) -> None:
    frame = adult_frame.copy()
    frame["age"] = frame["age"].astype("object")
    frame.loc[0, "age"] = "forty"
    with pytest.raises(SchemaErrors):
        validate_frame(frame)


def test_errors_are_collected_lazily(adult_frame: pd.DataFrame) -> None:
    """Several independent problems must be reported in a single pass."""
    frame = adult_frame.copy()
    frame.loc[0, "age"] = 5
    frame.loc[1, "hours_per_week"] = 500
    frame.loc[2, "sex"] = "Unknown"
    with pytest.raises(SchemaErrors) as error:
        validate_frame(frame)
    failed_columns = set(error.value.failure_cases["column"])
    assert {"age", "hours_per_week", "sex"} <= failed_columns


def test_schema_is_strict_and_coercing() -> None:
    assert ADULT_SCHEMA.strict is True
    assert ADULT_SCHEMA.coerce is True
    assert TARGET_COLUMN in ADULT_SCHEMA.columns
