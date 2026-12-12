"""Tests for the self-contained model export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from income_mlops.config import Config
from income_mlops.models.evaluate import THRESHOLD_FILENAME, run_evaluation
from income_mlops.models.export import (
    MODEL_FILENAME,
    MODEL_METADATA_FILENAME,
    build_metadata,
    export_champion,
)
from income_mlops.models.registry import promote_to_champion
from income_mlops.serving.predictor import Predictor
from tests.data.conftest import make_adult_frame


@pytest.fixture
def evaluated_config(trained_config: Config) -> Config:
    """A config with a champion alias and the artifacts `export` depends on.

    The champion is set explicitly rather than by waiting for the quality gate to pass. The
    synthetic fixture data is generated from a near-linear rule, so logistic regression is close
    to optimal there and the gate legitimately fails — which would silently skip these tests.
    The gate's own logic is covered in `test_evaluate.py`; here the subject is the export.
    """
    run_evaluation(trained_config)
    promote_to_champion(trained_config, "1")
    return trained_config


def test_build_metadata_requires_a_threshold(trained_config: Config) -> None:
    """Exporting without a threshold would silently serve at 0.5 instead."""
    with pytest.raises(FileNotFoundError, match="run `make evaluate`"):
        build_metadata(trained_config, "1")


def test_metadata_carries_provenance(evaluated_config: Config) -> None:
    metadata = build_metadata(evaluated_config, "3")

    assert metadata["model_version"] == "3"
    assert metadata["alias"] == evaluated_config.mlflow.champion_alias
    assert metadata["seed"] == evaluated_config.seed
    assert metadata["threshold"] is not None
    assert metadata["test_metrics"]["pr_auc"] > 0
    assert metadata["quality_gate_passed"] is not None
    # The data hashes are what tie a served model back to exact training data.
    assert len(metadata["data"]["train_sha256"]) == 64
    assert metadata["features"]["numeric"] == list(evaluated_config.features.numeric)


def _records(n_rows: int) -> list[dict[str, object]]:
    """Synthetic rows as plain dictionaries, as the API would receive them."""
    frame = make_adult_frame(n_rows=n_rows)
    return [{str(k): v for k, v in row.items()} for row in frame.to_dict(orient="records")]


def test_export_writes_a_loadable_artifact(evaluated_config: Config) -> None:
    directory = export_champion(evaluated_config)

    assert (directory / MODEL_FILENAME).is_file()
    assert (directory / MODEL_METADATA_FILENAME).is_file()

    predictor = Predictor.load(directory)
    records = _records(5)
    results = predictor.predict(records)
    assert len(results) == 5
    assert all(0.0 <= r["probability"] <= 1.0 for r in results)


def test_exported_threshold_matches_the_evaluation_artifact(evaluated_config: Config) -> None:
    """The served threshold must be the one chosen on validation, not a default."""
    directory = export_champion(evaluated_config)
    exported = json.loads((directory / MODEL_METADATA_FILENAME).read_text(encoding="utf-8"))
    chosen = json.loads(
        (evaluated_config.paths.artifacts_dir / THRESHOLD_FILENAME).read_text(encoding="utf-8")
    )
    assert exported["threshold"] == chosen["value"]


def test_export_is_independent_of_mlflow_after_the_fact(
    evaluated_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once exported, loading must not touch MLflow at all."""
    directory = export_champion(evaluated_config)

    def explode(*args: object, **kwargs: object) -> None:
        msg = "serving must not call MLflow"
        raise AssertionError(msg)

    monkeypatch.setattr("mlflow.sklearn.load_model", explode)
    monkeypatch.setattr("mlflow.set_tracking_uri", explode)

    predictor = Predictor.load(directory)
    assert predictor.predict(_records(2))


def test_export_tolerates_missing_optional_reports(
    evaluated_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing evaluation report degrades metadata, it does not block the export.

    The threshold is the one artifact whose absence is fatal (serving would silently fall back
    to 0.5); everything else is provenance that can be absent without changing a prediction.
    """
    (evaluated_config.paths.reports_dir / "evaluation.json").unlink()
    metadata = build_metadata(evaluated_config, "1")

    assert metadata["threshold"] is not None
    assert metadata["test_metrics"] == {}
    assert metadata["quality_gate_passed"] is None
