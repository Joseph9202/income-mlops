"""Tests for the predictor, without HTTP in the way."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from income_mlops.models.export import MODEL_FILENAME, MODEL_METADATA_FILENAME
from income_mlops.serving.predictor import FALLBACK_THRESHOLD, Predictor
from tests.api.conftest import TEST_THRESHOLD


@pytest.fixture
def predictor(exported_model: Path) -> Predictor:
    return Predictor.load(exported_model)


def test_load_reads_model_and_metadata(predictor: Predictor) -> None:
    assert predictor.model_version == "7"
    assert predictor.threshold == pytest.approx(TEST_THRESHOLD)
    assert len(predictor.expected_columns) == 10


def test_load_reports_a_missing_artifact(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="run `make export`"):
        Predictor.load(tmp_path)


def test_load_reports_missing_metadata(exported_model: Path, tmp_path: Path) -> None:
    (tmp_path / MODEL_FILENAME).write_bytes((exported_model / MODEL_FILENAME).read_bytes())
    with pytest.raises(FileNotFoundError, match=MODEL_METADATA_FILENAME):
        Predictor.load(tmp_path)


def test_missing_threshold_falls_back_to_a_half(exported_model: Path, tmp_path: Path) -> None:
    """A metadata file without a threshold must not silently predict nothing."""
    (tmp_path / MODEL_FILENAME).write_bytes((exported_model / MODEL_FILENAME).read_bytes())
    metadata = json.loads((exported_model / MODEL_METADATA_FILENAME).read_text(encoding="utf-8"))
    metadata.pop("threshold")
    (tmp_path / MODEL_METADATA_FILENAME).write_text(json.dumps(metadata), encoding="utf-8")

    assert Predictor.load(tmp_path).threshold == pytest.approx(FALLBACK_THRESHOLD)


def test_predict_returns_one_result_per_record(
    predictor: Predictor, valid_record: dict[str, object]
) -> None:
    results = predictor.predict([valid_record, valid_record])
    assert len(results) == 2
    for result in results:
        assert 0.0 <= result["probability"] <= 1.0
        assert result["prediction"] in (0, 1)
        assert result["model_version"] == "7"


def test_predict_is_deterministic(predictor: Predictor, valid_record: dict[str, object]) -> None:
    first = predictor.predict([valid_record])[0]["probability"]
    second = predictor.predict([valid_record])[0]["probability"]
    assert first == second


def test_predict_rejects_an_empty_list(predictor: Predictor) -> None:
    with pytest.raises(ValueError, match="no records"):
        predictor.predict([])


def test_column_order_does_not_change_the_result(
    predictor: Predictor, valid_record: dict[str, object]
) -> None:
    """The predictor reindexes, so a differently ordered payload scores identically."""
    reversed_record = dict(reversed(list(valid_record.items())))
    assert predictor.predict([valid_record])[0]["probability"] == pytest.approx(
        predictor.predict([reversed_record])[0]["probability"]
    )


def test_extra_keys_in_a_record_are_ignored(
    predictor: Predictor, valid_record: dict[str, object]
) -> None:
    """Defence in depth: even if `sex` reached the predictor, it cannot affect the score."""
    tampered = {**valid_record, "sex": "Female", "race": "Other", "fnlwgt": 1}
    assert predictor.predict([tampered])[0]["probability"] == pytest.approx(
        predictor.predict([valid_record])[0]["probability"]
    )


def test_label_matches_the_prediction(
    predictor: Predictor, valid_record: dict[str, object]
) -> None:
    high = predictor.predict([{**valid_record, "capital_gain": 99_999}])[0]
    low = predictor.predict(
        [{**valid_record, "age": 18, "education_num": 1, "hours_per_week": 1, "capital_gain": 0}]
    )[0]
    assert high["label"] == (">50K" if high["prediction"] else "<=50K")
    assert low["label"] == (">50K" if low["prediction"] else "<=50K")
    assert high["probability"] > low["probability"]


def test_predict_frame_returns_arrays(
    predictor: Predictor, valid_record: dict[str, object]
) -> None:
    import pandas as pd

    frame = pd.DataFrame([valid_record]).reindex(columns=predictor.expected_columns)
    probabilities, predictions = predictor.predict_frame(frame)
    assert isinstance(probabilities, np.ndarray)
    assert probabilities.shape == (1,)
    assert predictions[0] == int(probabilities[0] >= predictor.threshold)
