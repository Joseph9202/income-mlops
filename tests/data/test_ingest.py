"""Tests for the ingestion transforms.

Only the pure transformations are tested; the OpenML download itself is not exercised, so the
suite stays offline and fast.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from income_mlops.config import Config
from income_mlops.data import ingest as ingest_module
from income_mlops.data.ingest import (
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    SOURCE_TARGET_COLUMN,
    encode_target,
    ingest,
    load_raw,
    replace_missing_markers,
    to_snake_case,
)
from income_mlops.data.schema import TARGET_COLUMN, validate_frame


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("age", "age"),
        ("education-num", "education_num"),
        ("hours-per-week", "hours_per_week"),
        ("marital-status", "marital_status"),
        ("native-country", "native_country"),
        ("capital gain", "capital_gain"),
        ("capitalGain", "capital_gain"),
        ("  Age  ", "age"),
        ("class", "class"),
    ],
)
def test_to_snake_case(raw: str, expected: str) -> None:
    assert to_snake_case(raw) == expected


def test_replace_missing_markers_replaces_question_marks() -> None:
    frame = pd.DataFrame({"workclass": ["Private", "?", " ? ", None], "age": [1, 2, 3, 4]})
    result = replace_missing_markers(frame)
    assert result["workclass"].isna().sum() == 3
    assert result["workclass"].iloc[0] == "Private"


def test_replace_missing_markers_normalises_text_to_string_dtype() -> None:
    frame = pd.DataFrame({"sex": pd.Categorical(["Male", "Female"]), "age": [30, 40]})
    result = replace_missing_markers(frame)
    assert result["sex"].dtype == pd.StringDtype()
    assert result["age"].dtype.kind == "i"


def test_replace_missing_markers_is_a_noop_on_clean_data() -> None:
    """Version 2 of the dataset already uses NaN, so clean input must survive unchanged."""
    frame = pd.DataFrame({"workclass": ["Private", "Local-gov"], "age": [30, 40]})
    result = replace_missing_markers(frame)
    assert result["workclass"].tolist() == ["Private", "Local-gov"]
    assert not result.isna().to_numpy().any()


def test_replace_missing_markers_does_not_mutate_input() -> None:
    frame = pd.DataFrame({"workclass": ["?"], "age": [30]})
    replace_missing_markers(frame)
    assert frame.loc[0, "workclass"] == "?"


def test_encode_target_maps_labels_to_binary() -> None:
    frame = pd.DataFrame(
        {
            "age": [30, 40, 50],
            SOURCE_TARGET_COLUMN: [POSITIVE_LABEL, NEGATIVE_LABEL, POSITIVE_LABEL],
        }
    )
    result = encode_target(frame, "income")
    assert SOURCE_TARGET_COLUMN not in result.columns
    assert result["income"].tolist() == [1, 0, 1]
    assert result["income"].dtype == "int8"


def test_encode_target_tolerates_padded_labels() -> None:
    frame = pd.DataFrame({SOURCE_TARGET_COLUMN: [f" {POSITIVE_LABEL} ", NEGATIVE_LABEL]})
    assert encode_target(frame, "income")["income"].tolist() == [1, 0]


def test_encode_target_rejects_unknown_labels() -> None:
    frame = pd.DataFrame({SOURCE_TARGET_COLUMN: [POSITIVE_LABEL, "100K"]})
    with pytest.raises(ValueError, match="unexpected target labels"):
        encode_target(frame, "income")


def test_encode_target_rejects_missing_labels() -> None:
    frame = pd.DataFrame({SOURCE_TARGET_COLUMN: [POSITIVE_LABEL, None]})
    with pytest.raises(ValueError, match="missing labels"):
        encode_target(frame, "income")


def test_encode_target_requires_the_source_column() -> None:
    with pytest.raises(ValueError, match=f"expected column '{SOURCE_TARGET_COLUMN}'"):
        encode_target(pd.DataFrame({"age": [1]}), "income")


# --------------------------------------------------------------------------- ingest()
# The OpenML download is replaced by a synthetic frame shaped like the real response, so the
# orchestration (renaming, target encoding, sampling, writing) is covered without network access.


@pytest.fixture
def openml_like_frame(adult_frame: pd.DataFrame) -> pd.DataFrame:
    """A synthetic frame in the shape OpenML returns: hyphenated names, textual labels."""
    frame = adult_frame.rename(
        columns={
            "education_num": "education-num",
            "marital_status": "marital-status",
            "capital_gain": "capital-gain",
            "capital_loss": "capital-loss",
            "hours_per_week": "hours-per-week",
            "native_country": "native-country",
        }
    )
    labels = frame.pop(TARGET_COLUMN).map({1: POSITIVE_LABEL, 0: NEGATIVE_LABEL})
    frame[SOURCE_TARGET_COLUMN] = labels.astype("string")
    return frame


@pytest.fixture
def ingest_config(default_config: Config, tmp_path: Path) -> Config:
    """The default config writing to a temporary raw directory."""
    return default_config.model_copy(
        update={"paths": default_config.paths.model_copy(update={"raw_dir": tmp_path / "raw"})}
    )


def test_ingest_writes_a_contract_compliant_parquet(
    monkeypatch: pytest.MonkeyPatch, ingest_config: Config, openml_like_frame: pd.DataFrame
) -> None:
    monkeypatch.setattr(ingest_module, "download_raw_frame", lambda *_: openml_like_frame)
    frame = ingest(ingest_config)

    assert ingest_config.raw_data_path.is_file()
    assert "education_num" in frame.columns
    assert "education-num" not in frame.columns
    assert SOURCE_TARGET_COLUMN not in frame.columns
    # The written file must satisfy the data contract immediately.
    validate_frame(pd.read_parquet(ingest_config.raw_data_path), name="ingested")


def test_ingest_respects_sample_rows(
    monkeypatch: pytest.MonkeyPatch, ingest_config: Config, openml_like_frame: pd.DataFrame
) -> None:
    monkeypatch.setattr(ingest_module, "download_raw_frame", lambda *_: openml_like_frame)
    config = ingest_config.model_copy(
        update={"data": ingest_config.data.model_copy(update={"sample_rows": 25})}
    )
    assert len(ingest(config)) == 25


def test_ingest_ignores_sample_rows_larger_than_the_dataset(
    monkeypatch: pytest.MonkeyPatch, ingest_config: Config, openml_like_frame: pd.DataFrame
) -> None:
    monkeypatch.setattr(ingest_module, "download_raw_frame", lambda *_: openml_like_frame)
    config = ingest_config.model_copy(
        update={"data": ingest_config.data.model_copy(update={"sample_rows": 10_000})}
    )
    assert len(ingest(config)) == len(openml_like_frame)


def test_ingest_sampling_is_deterministic(
    monkeypatch: pytest.MonkeyPatch, ingest_config: Config, openml_like_frame: pd.DataFrame
) -> None:
    monkeypatch.setattr(ingest_module, "download_raw_frame", lambda *_: openml_like_frame)
    config = ingest_config.model_copy(
        update={"data": ingest_config.data.model_copy(update={"sample_rows": 30})}
    )
    pd.testing.assert_frame_equal(ingest(config), ingest(config))


def test_load_raw_round_trips(
    monkeypatch: pytest.MonkeyPatch, ingest_config: Config, openml_like_frame: pd.DataFrame
) -> None:
    monkeypatch.setattr(ingest_module, "download_raw_frame", lambda *_: openml_like_frame)
    written = ingest(ingest_config)
    pd.testing.assert_frame_equal(load_raw(ingest_config), written)


def test_load_raw_reports_missing_file(ingest_config: Config) -> None:
    with pytest.raises(FileNotFoundError, match="run `make data`"):
        load_raw(ingest_config)
