"""MLflow Model Registry helpers.

The project uses **aliases**, not the deprecated Staging/Production stages:

* `challenger` — the model Phase 4 just trained. Registered unconditionally.
* `champion` — the model that passed the Phase 5 quality gate. Only an alias move, so the
  promotion is a single, auditable, reversible operation.

Phase 6 exports the champion to `artifacts/model/`, so the serving API never talks to MLflow.
"""

from __future__ import annotations

from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion

from income_mlops.config import Config
from income_mlops.logging_setup import get_logger

logger = get_logger(__name__)

#: Name given to the logged model inside a run.
MODEL_ARTIFACT_NAME = "model"


def register_model_version(config: Config, model_uri: str, run_id: str | None = None) -> str:
    """Register an already-logged model as a new version.

    ``model_uri`` must be the URI MLflow returned from ``log_model`` (``models:/<model_id>``).
    MLflow 3 stores logged models as first-class entities rather than under the run's artifact
    path — ``MlflowClient.list_artifacts(run_id)`` is empty — so a hand-built
    ``runs:/<run_id>/model`` string is not a reliable source.

    Args:
        config: Validated project configuration.
        model_uri: The URI returned by ``mlflow.sklearn.log_model``.
        run_id: Optional run id, recorded for lineage.

    Returns:
        The new version number, as a string.
    """
    client = MlflowClient()
    name = config.mlflow.registered_model_name
    if not any(model.name == name for model in client.search_registered_models(f"name='{name}'")):
        client.create_registered_model(
            name,
            description="Binary income classifier (>50K USD) served by the FastAPI app.",
        )
        logger.info("Created registered model '%s'", name)

    version = client.create_model_version(name=name, source=model_uri, run_id=run_id)
    logger.info("Registered '%s' version %s from %s", name, version.version, model_uri)
    return str(version.version)


def set_alias(config: Config, alias: str, version: str) -> None:
    """Point an alias at a model version.

    Args:
        config: Validated project configuration.
        alias: Alias name, e.g. ``"challenger"`` or ``"champion"``.
        version: The version to point at.
    """
    MlflowClient().set_registered_model_alias(config.mlflow.registered_model_name, alias, version)
    logger.info("Alias '%s' -> %s version %s", alias, config.mlflow.registered_model_name, version)


def register_challenger(config: Config, model_uri: str, run_id: str | None = None) -> str:
    """Register a freshly trained model and mark it as the challenger.

    Args:
        config: Validated project configuration.
        model_uri: The URI returned by ``mlflow.sklearn.log_model``.
        run_id: Optional run id, recorded for lineage.

    Returns:
        The registered version number.
    """
    version = register_model_version(config, model_uri, run_id)
    set_alias(config, config.mlflow.challenger_alias, version)
    return version


def promote_to_champion(config: Config, version: str) -> None:
    """Promote a version to champion, after the quality gate has passed.

    Args:
        config: Validated project configuration.
        version: The version to promote.
    """
    set_alias(config, config.mlflow.champion_alias, version)


def get_version_by_alias(config: Config, alias: str) -> ModelVersion:
    """Look up the model version an alias currently points at.

    Args:
        config: Validated project configuration.
        alias: Alias name.

    Returns:
        The model version entity.

    Raises:
        mlflow.exceptions.MlflowException: If the alias does not exist.
    """
    return MlflowClient().get_model_version_by_alias(config.mlflow.registered_model_name, alias)
