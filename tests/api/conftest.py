"""Fixtures for the serving tests.

A real but tiny model is exported to a temporary directory, so the API is exercised end to end
without needing `make train`, MLflow, or the downloaded dataset.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from income_mlops.config import Config
from income_mlops.features.build import split_features_target
from income_mlops.models.export import MODEL_FILENAME, MODEL_METADATA_FILENAME
from income_mlops.models.train import BASE_PARAMS, build_pipeline
from tests.data.conftest import make_adult_frame

TEST_THRESHOLD = 0.35


@pytest.fixture(scope="session")
def exported_model(tmp_path_factory: pytest.TempPathFactory, default_config: Config) -> Path:
    """Train a small pipeline and write it in the exported artifact layout."""
    directory = tmp_path_factory.mktemp("model")
    frame = make_adult_frame(n_rows=400)
    features, target = split_features_target(frame, default_config)
    pipeline = build_pipeline(
        default_config, {**BASE_PARAMS, "n_estimators": 30, "random_state": default_config.seed}
    ).fit(features, target)

    joblib.dump(pipeline, directory / MODEL_FILENAME)
    (directory / MODEL_METADATA_FILENAME).write_text(
        json.dumps(
            {
                "model_name": "income-classifier",
                "model_version": "7",
                "alias": "champion",
                "exported_at": "2026-01-01T00:00:00+00:00",
                "seed": default_config.seed,
                "threshold": TEST_THRESHOLD,
                "threshold_strategy": "max_f1",
                "features": {
                    "numeric": list(default_config.features.numeric),
                    "categorical": list(default_config.features.categorical),
                },
                "test_metrics": {"pr_auc": 0.84, "roc_auc": 0.93},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return directory


@pytest.fixture
def client(
    exported_model: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    """A TestClient with the model mounted and prediction logs redirected."""
    monkeypatch.setenv("MODEL_PATH", str(exported_model))
    monkeypatch.setenv("INCOME_MLOPS_CONFIG", "configs/config.yaml")

    from income_mlops.serving.app import app

    with TestClient(app) as test_client:
        app.state.prediction_log = tmp_path / "predictions.jsonl"
        yield test_client


@pytest.fixture
def degraded_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """A TestClient pointed at a directory with no model in it."""
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing"))

    from income_mlops.serving.app import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_record() -> dict[str, object]:
    """A request payload that satisfies every constraint."""
    return {
        "age": 39,
        "education_num": 13,
        "hours_per_week": 40,
        "capital_gain": 2174,
        "capital_loss": 0,
        "workclass": "State-gov",
        "marital_status": "Never-married",
        "occupation": "Adm-clerical",
        "relationship": "Not-in-family",
        "native_country": "United-States",
    }
