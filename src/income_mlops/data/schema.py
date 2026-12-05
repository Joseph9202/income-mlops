"""Data contract for the ingested dataset, expressed as a pandera schema.

The schema runs right after ingestion and again on every split, so a change in the upstream
dataset (a renamed category, an out-of-range age, a non-binary target) fails the pipeline
immediately instead of silently degrading the model.

Ranges are deliberately slightly wider than the values observed in version 2 of the dataset:
the contract should reject *impossible* records, not merely unusual ones.
"""

from __future__ import annotations

from typing import Final

import pandas as pd
import pandera.pandas as pa

from income_mlops.logging_setup import get_logger

logger = get_logger(__name__)

# ----------------------------------------------------------------------------- categories
WORKCLASS_CATEGORIES: Final = (
    "Federal-gov",
    "Local-gov",
    "Never-worked",
    "Private",
    "Self-emp-inc",
    "Self-emp-not-inc",
    "State-gov",
    "Without-pay",
)

EDUCATION_CATEGORIES: Final = (
    "Preschool",
    "1st-4th",
    "5th-6th",
    "7th-8th",
    "9th",
    "10th",
    "11th",
    "12th",
    "HS-grad",
    "Some-college",
    "Assoc-voc",
    "Assoc-acdm",
    "Bachelors",
    "Masters",
    "Prof-school",
    "Doctorate",
)

MARITAL_STATUS_CATEGORIES: Final = (
    "Divorced",
    "Married-AF-spouse",
    "Married-civ-spouse",
    "Married-spouse-absent",
    "Never-married",
    "Separated",
    "Widowed",
)

OCCUPATION_CATEGORIES: Final = (
    "Adm-clerical",
    "Armed-Forces",
    "Craft-repair",
    "Exec-managerial",
    "Farming-fishing",
    "Handlers-cleaners",
    "Machine-op-inspct",
    "Other-service",
    "Priv-house-serv",
    "Prof-specialty",
    "Protective-serv",
    "Sales",
    "Tech-support",
    "Transport-moving",
)

RELATIONSHIP_CATEGORIES: Final = (
    "Husband",
    "Not-in-family",
    "Other-relative",
    "Own-child",
    "Unmarried",
    "Wife",
)

RACE_CATEGORIES: Final = (
    "Amer-Indian-Eskimo",
    "Asian-Pac-Islander",
    "Black",
    "Other",
    "White",
)

SEX_CATEGORIES: Final = ("Female", "Male")

NATIVE_COUNTRY_CATEGORIES: Final = (
    "Cambodia",
    "Canada",
    "China",
    "Columbia",
    "Cuba",
    "Dominican-Republic",
    "Ecuador",
    "El-Salvador",
    "England",
    "France",
    "Germany",
    "Greece",
    "Guatemala",
    "Haiti",
    "Holand-Netherlands",
    "Honduras",
    "Hong",
    "Hungary",
    "India",
    "Iran",
    "Ireland",
    "Italy",
    "Jamaica",
    "Japan",
    "Laos",
    "Mexico",
    "Nicaragua",
    "Outlying-US(Guam-USVI-etc)",
    "Peru",
    "Philippines",
    "Poland",
    "Portugal",
    "Puerto-Rico",
    "Scotland",
    "South",
    "Taiwan",
    "Thailand",
    "Trinadad&Tobago",
    "United-States",
    "Vietnam",
    "Yugoslavia",
)

TARGET_COLUMN: Final = "income"

#: Columns the upstream source leaves empty for a noticeable share of records.
NULLABLE_COLUMNS: Final = ("workclass", "occupation", "native_country")

# ----------------------------------------------------------------------------- schema
#: Contract for data/raw/adult.parquet and every processed split.
ADULT_SCHEMA: Final = pa.DataFrameSchema(
    name="adult",
    description="Normalised census records with a binary income target.",
    columns={
        # Legal working age through the dataset's top-coded maximum.
        "age": pa.Column(int, pa.Check.in_range(17, 90), nullable=False),
        "workclass": pa.Column(str, pa.Check.isin(WORKCLASS_CATEGORIES), nullable=True),
        # Census sampling weight: large, strictly positive, excluded as a feature.
        "fnlwgt": pa.Column(int, pa.Check.in_range(1, 2_000_000), nullable=False),
        "education": pa.Column(str, pa.Check.isin(EDUCATION_CATEGORIES), nullable=False),
        # Ordinal encoding of `education`, 1 (Preschool) to 16 (Doctorate).
        "education_num": pa.Column(int, pa.Check.in_range(1, 16), nullable=False),
        "marital_status": pa.Column(
            str, pa.Check.isin(MARITAL_STATUS_CATEGORIES), nullable=False
        ),
        "occupation": pa.Column(str, pa.Check.isin(OCCUPATION_CATEGORIES), nullable=True),
        "relationship": pa.Column(str, pa.Check.isin(RELATIONSHIP_CATEGORIES), nullable=False),
        "race": pa.Column(str, pa.Check.isin(RACE_CATEGORIES), nullable=False),
        "sex": pa.Column(str, pa.Check.isin(SEX_CATEGORIES), nullable=False),
        # Top-coded at 99999 in the source data.
        "capital_gain": pa.Column(int, pa.Check.in_range(0, 99_999), nullable=False),
        "capital_loss": pa.Column(int, pa.Check.in_range(0, 99_999), nullable=False),
        # At least one hour, at most every waking hour of the week.
        "hours_per_week": pa.Column(int, pa.Check.in_range(1, 99), nullable=False),
        "native_country": pa.Column(
            str, pa.Check.isin(NATIVE_COUNTRY_CATEGORIES), nullable=True
        ),
        TARGET_COLUMN: pa.Column(int, pa.Check.isin((0, 1)), nullable=False),
    },
    # Reject unknown columns: an upstream addition must be an explicit decision.
    strict=True,
    # Cast to the declared dtypes (parquet round-trips can widen int8 to int64 and back).
    coerce=True,
    ordered=False,
)


def validate_frame(frame: pd.DataFrame, *, name: str = "dataset") -> pd.DataFrame:
    """Validate a frame against the adult data contract.

    Args:
        frame: Frame to validate.
        name: Label used in log messages, e.g. ``"train"``.

    Returns:
        The validated (and dtype-coerced) frame.

    Raises:
        pandera.errors.SchemaErrors: If any check fails. All failures are collected, not just
            the first, so a broken upstream dataset is reported in one pass.
    """
    validated: pd.DataFrame = ADULT_SCHEMA.validate(frame, lazy=True)
    logger.info("Schema validation passed for %s: %d rows", name, len(validated))
    return validated
