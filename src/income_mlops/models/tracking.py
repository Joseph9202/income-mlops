"""MLflow setup, in one place.

The tracking backend is a local SQLite file, so the whole experiment history is a single
artifact in the repository root and needs no server. `make mlflow-ui` opens it.
"""

from __future__ import annotations

from typing import Any

import mlflow

from income_mlops.config import Config, project_root
from income_mlops.logging_setup import get_logger

logger = get_logger(__name__)


def resolve_tracking_uri(uri: str) -> str:
    """Make a relative SQLite tracking URI absolute.

    `sqlite:///mlflow.db` is relative to the working directory, so running `make train` from a
    subdirectory would silently create a second database. Anchoring it to the repository root
    means every command writes to the same place. Any other URI is returned untouched.

    Args:
        uri: The configured tracking URI.

    Returns:
        The URI MLflow should use.
    """
    prefix = "sqlite:///"
    if uri.startswith(prefix) and not uri.startswith(f"{prefix}/"):
        return f"{prefix}{project_root() / uri.removeprefix(prefix)}"
    return uri


def setup_mlflow(config: Config, experiment: str) -> str:
    """Point MLflow at the configured backend and select an experiment.

    Args:
        config: Validated project configuration.
        experiment: Experiment name to create or reuse.

    Returns:
        The experiment id.
    """
    uri = resolve_tracking_uri(config.mlflow.tracking_uri)
    mlflow.set_tracking_uri(uri)
    experiment_info = mlflow.set_experiment(experiment)
    logger.info("MLflow tracking at %s, experiment '%s'", uri, experiment)
    return str(experiment_info.experiment_id)


def log_dataset_context(config: Config, extra: dict[str, Any] | None = None) -> None:
    """Record which data and settings produced the active run.

    Args:
        config: Validated project configuration.
        extra: Additional parameters to log alongside the dataset context.
    """
    params: dict[str, Any] = {
        "seed": config.seed,
        "openml_name": config.data.openml_name,
        "openml_version": config.data.openml_version,
        "sample_rows": config.data.sample_rows,
        "n_numeric_features": len(config.features.numeric),
        "n_categorical_features": len(config.features.categorical),
        "min_frequency": config.features.min_frequency,
    }
    if extra:
        params.update(extra)
    mlflow.log_params(params)
