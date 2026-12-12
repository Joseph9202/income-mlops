"""Export the champion model to a self-contained artifact directory.

The serving API must not depend on MLflow — not the server, not the library, not the registry.
So this step reads the `champion` alias once, at build time, and writes a plain
`artifacts/model/` directory that the API loads directly:

```
artifacts/model/
  model.joblib     the fitted sklearn pipeline (preprocessor + LightGBM)
  metadata.json    registry version, threshold, test metrics, data hash, export timestamp
```

Keeping MLflow out of the runtime image drops a large dependency tree from the container and
removes a network dependency from the serving path.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow
from sklearn.pipeline import Pipeline

from income_mlops import __version__
from income_mlops.artifact import MODEL_FILENAME, MODEL_METADATA_FILENAME
from income_mlops.config import Config, load_config, resolve_path
from income_mlops.data.split import METADATA_FILENAME
from income_mlops.logging_setup import get_logger, setup_logging
from income_mlops.models.evaluate import EVALUATION_FILENAME, THRESHOLD_FILENAME
from income_mlops.models.registry import get_version_by_alias
from income_mlops.models.tracking import setup_mlflow

logger = get_logger(__name__)

__all__ = ["MODEL_FILENAME", "MODEL_METADATA_FILENAME", "build_metadata", "export_champion"]


def _read_json(path: Path) -> dict[str, Any]:
    """Read a JSON file, returning an empty mapping when it does not exist."""
    if not path.is_file():
        logger.warning("Expected file not found, exporting without it: %s", path)
        return {}
    parsed: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return parsed


def build_metadata(config: Config, version: str) -> dict[str, Any]:
    """Assemble everything the API needs to describe the model it is serving.

    Args:
        config: Validated project configuration.
        version: The registry version being exported.

    Returns:
        A JSON-serialisable mapping.

    Raises:
        FileNotFoundError: If the decision threshold is missing, since serving without it
            would silently fall back to 0.5 and change every prediction.
    """
    reports_dir = resolve_path(config.paths.reports_dir)
    artifacts_dir = resolve_path(config.paths.artifacts_dir)

    threshold_path = artifacts_dir / THRESHOLD_FILENAME
    if not threshold_path.is_file():
        msg = f"threshold artifact not found at {threshold_path}; run `make evaluate` first"
        raise FileNotFoundError(msg)
    threshold = _read_json(threshold_path)

    evaluation = _read_json(reports_dir / EVALUATION_FILENAME)
    split_metadata = _read_json(resolve_path(config.paths.processed_dir) / METADATA_FILENAME)

    return {
        "model_name": config.mlflow.registered_model_name,
        "model_version": version,
        "alias": config.mlflow.champion_alias,
        "package_version": __version__,
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": config.seed,
        "threshold": threshold.get("value"),
        "threshold_strategy": threshold.get("strategy"),
        "features": {
            "numeric": list(config.features.numeric),
            "categorical": list(config.features.categorical),
        },
        "test_metrics": evaluation.get("candidate", {}).get("metrics", {}),
        "baseline_test_metrics": evaluation.get("baseline", {}).get("metrics", {}),
        "quality_gate_passed": evaluation.get("quality_gate_passed"),
        "data": {
            "raw_sha256": split_metadata.get("source", {}).get("raw_sha256"),
            "train_sha256": split_metadata.get("splits", {}).get("train", {}).get("sha256"),
            "test_sha256": split_metadata.get("splits", {}).get("test", {}).get("sha256"),
            "total_rows": split_metadata.get("total_rows"),
        },
    }


def export_champion(config: Config) -> Path:
    """Write the champion model and its metadata to the serving directory.

    Args:
        config: Validated project configuration.

    Returns:
        The directory that was written.
    """
    setup_mlflow(config, config.mlflow.training_experiment)
    alias = config.mlflow.champion_alias
    version = get_version_by_alias(config, alias)
    uri = f"models:/{config.mlflow.registered_model_name}@{alias}"
    logger.info("Loading %s (version %s)", uri, version.version)
    pipeline: Pipeline = mlflow.sklearn.load_model(uri)

    metadata = build_metadata(config, str(version.version))

    target = resolve_path(config.serving.model_path)
    target.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, target / MODEL_FILENAME)
    (target / MODEL_METADATA_FILENAME).write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    size_mb = (target / MODEL_FILENAME).stat().st_size / 1_048_576
    logger.info(
        "Exported version %s to %s (%.1f MB), threshold %.4f",
        metadata["model_version"],
        target,
        size_mb,
        metadata["threshold"],
    )
    return target


def main() -> None:
    """CLI entry point: export the champion model."""
    setup_logging()
    export_champion(load_config())


if __name__ == "__main__":
    main()
