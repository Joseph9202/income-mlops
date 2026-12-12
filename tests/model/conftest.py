"""Shared fixtures for the model tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from income_mlops.config import Config
from income_mlops.data.split import run_split
from income_mlops.models.train import train
from tests.data.conftest import make_adult_frame


@pytest.fixture
def trained_config(default_config: Config, tmp_path: Path) -> Config:
    """A tiny trained challenger with its own MLflow backend and output directories."""
    config = default_config.model_copy(
        update={
            "tuning": default_config.tuning.model_copy(
                update={"n_trials": 2, "cv_folds": 2, "pruning": False}
            ),
            "model": default_config.model.model_copy(
                update={"n_estimators": 30, "early_stopping_rounds": 5}
            ),
            "evaluation": default_config.evaluation.model_copy(
                update={"permutation_repeats": 1, "min_segment_size": 5, "pr_auc_margin": 0.0}
            ),
            "mlflow": default_config.mlflow.model_copy(
                update={"tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}"}
            ),
            "paths": default_config.paths.model_copy(
                update={
                    "raw_dir": tmp_path / "raw",
                    "processed_dir": tmp_path / "processed",
                    "reports_dir": tmp_path / "reports",
                    "artifacts_dir": tmp_path / "artifacts",
                }
            ),
            "serving": default_config.serving.model_copy(
                update={"model_path": tmp_path / "artifacts" / "model"}
            ),
        }
    )
    # Go through the real ingest -> split path so split_metadata.json (and its SHA-256
    # provenance hashes) exists, exactly as `make data` would produce it.
    config.raw_data_path.parent.mkdir(parents=True, exist_ok=True)
    make_adult_frame(n_rows=900).to_parquet(config.raw_data_path, index=False)
    run_split(config)

    train(config)
    return config
