"""Download the raw dataset from OpenML and normalise it to a stable parquet file.

Run with ``python -m income_mlops.data.ingest`` (or ``make data``). The output is the single
source of truth for every later stage, so this module only *normalises* — it never drops rows,
imputes values or engineers features.
"""

from __future__ import annotations

import re
from typing import Final

import pandas as pd
from sklearn.datasets import fetch_openml

from income_mlops.config import Config, load_config, resolve_path
from income_mlops.logging_setup import get_logger, setup_logging

logger = get_logger(__name__)

#: OpenML ships the target as this column; we rename it to the configured target name.
SOURCE_TARGET_COLUMN: Final = "class"
#: Label meaning "income above 50K USD", mapped to 1.
POSITIVE_LABEL: Final = ">50K"
NEGATIVE_LABEL: Final = "<=50K"
#: Legacy missing-value marker in the original UCI files.
MISSING_MARKER: Final = "?"


def to_snake_case(name: str) -> str:
    """Convert a column name to snake_case.

    Args:
        name: Original column name, e.g. ``"education-num"`` or ``"capitalGain"``.

    Returns:
        The snake_case version, e.g. ``"education_num"`` or ``"capital_gain"``.
    """
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name.strip())
    return re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()


def download_raw_frame(openml_name: str, openml_version: int) -> pd.DataFrame:
    """Fetch the dataset from OpenML as a pandas DataFrame.

    Args:
        openml_name: OpenML dataset name, e.g. ``"adult"``.
        openml_version: OpenML dataset version.

    Returns:
        The raw frame, features and target together, exactly as published.
    """
    logger.info("Fetching '%s' version %s from OpenML", openml_name, openml_version)
    bunch = fetch_openml(
        name=openml_name,
        version=openml_version,
        as_frame=True,
        parser="auto",
    )
    frame: pd.DataFrame = bunch.frame
    logger.info("Downloaded %d rows x %d columns", *frame.shape)
    return frame


def replace_missing_markers(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace the legacy ``"?"`` marker with proper missing values.

    Version 2 of the OpenML dataset already publishes these as NaN, so this is normally a no-op.
    It is kept as a defensive step because the raw UCI files and other versions do use ``"?"``,
    and a silently ingested ``"?"`` category would poison the encoder.

    Args:
        frame: Raw frame.

    Returns:
        A new frame with ``"?"`` replaced by ``pd.NA``.
    """
    text_columns = [
        column
        for column in frame.columns
        if isinstance(frame[column].dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(frame[column])
        or pd.api.types.is_object_dtype(frame[column])
    ]
    result = frame.copy()
    replaced = 0
    for column in text_columns:
        as_string = result[column].astype("string")
        mask = as_string.str.strip() == MISSING_MARKER
        count = int(mask.sum())
        if count:
            replaced += count
            result[column] = as_string.mask(mask, pd.NA)
        else:
            result[column] = as_string
    logger.info(
        "Normalised %d text columns to string dtype; replaced %d '%s' markers",
        len(text_columns),
        replaced,
        MISSING_MARKER,
    )
    return result


def encode_target(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    """Rename the source label column and encode it as 0/1.

    Args:
        frame: Frame containing the ``class`` column.
        target: Desired target column name, from the configuration.

    Returns:
        A new frame whose ``target`` column is an ``int8`` of 0/1.

    Raises:
        ValueError: If the label column is missing or holds unexpected values.
    """
    if SOURCE_TARGET_COLUMN not in frame.columns:
        msg = f"expected column '{SOURCE_TARGET_COLUMN}' in the downloaded data"
        raise ValueError(msg)

    labels = frame[SOURCE_TARGET_COLUMN].astype("string").str.strip()
    unexpected = set(labels.dropna().unique()) - {POSITIVE_LABEL, NEGATIVE_LABEL}
    if unexpected:
        msg = f"unexpected target labels: {sorted(unexpected)}"
        raise ValueError(msg)
    if labels.isna().any():
        msg = f"target column has {int(labels.isna().sum())} missing labels"
        raise ValueError(msg)

    result = frame.drop(columns=[SOURCE_TARGET_COLUMN])
    result[target] = (labels == POSITIVE_LABEL).astype("int8")
    logger.info(
        "Encoded target '%s': %d positives (%.2f%% prevalence)",
        target,
        int(result[target].sum()),
        100 * float(result[target].mean()),
    )
    return result


def ingest(config: Config) -> pd.DataFrame:
    """Download, normalise and persist the raw dataset.

    Steps: fetch from OpenML, replace ``"?"`` with missing values, rename columns to snake_case,
    encode the target as 0/1, optionally subsample, and write parquet.

    Args:
        config: Validated project configuration.

    Returns:
        The normalised frame that was written to disk.
    """
    frame = download_raw_frame(config.data.openml_name, config.data.openml_version)
    frame = replace_missing_markers(frame)
    frame = frame.rename(columns={column: to_snake_case(column) for column in frame.columns})
    frame = encode_target(frame, config.features.target)

    if config.data.sample_rows is not None and config.data.sample_rows < len(frame):
        frame = frame.sample(
            n=config.data.sample_rows,
            random_state=config.seed,
        ).reset_index(drop=True)
        logger.info("Subsampled to %d rows (data.sample_rows)", len(frame))

    output_path = config.raw_data_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output_path, index=False)
    logger.info("Wrote %d rows x %d columns to %s", *frame.shape, output_path)
    return frame


def load_raw(config: Config) -> pd.DataFrame:
    """Read the ingested parquet file.

    Args:
        config: Validated project configuration.

    Returns:
        The normalised raw frame.

    Raises:
        FileNotFoundError: If the file does not exist yet.
    """
    path = config.raw_data_path
    if not path.is_file():
        msg = f"raw data not found at {path}; run `make data` first"
        raise FileNotFoundError(msg)
    frame: pd.DataFrame = pd.read_parquet(path)
    return frame


def main() -> None:
    """CLI entry point: ingest the dataset using the configured settings."""
    setup_logging()
    config = load_config()
    frame = ingest(config)
    logger.info(
        "Ingestion complete: %s (%d rows)",
        resolve_path(config.raw_data_path),
        len(frame),
    )


if __name__ == "__main__":
    main()
