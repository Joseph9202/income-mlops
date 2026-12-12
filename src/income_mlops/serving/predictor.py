"""Load the exported model and turn records into predictions.

This class is the only place that knows how a prediction is produced, so the API routes stay
thin and the logic is testable without HTTP.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from income_mlops.logging_setup import get_logger
from income_mlops.models.export import MODEL_FILENAME, MODEL_METADATA_FILENAME

logger = get_logger(__name__)

POSITIVE_LABEL = ">50K"
NEGATIVE_LABEL = "<=50K"

#: Used only if the exported metadata somehow lacks a threshold.
FALLBACK_THRESHOLD = 0.5


class ModelNotLoadedError(RuntimeError):
    """Raised when a prediction is requested before the model is available."""


class Predictor:
    """A loaded pipeline plus the decision threshold chosen on validation."""

    def __init__(self, pipeline: Pipeline, metadata: dict[str, Any]) -> None:
        """Store the fitted pipeline and its metadata.

        Args:
            pipeline: The fitted sklearn pipeline.
            metadata: Contents of `metadata.json`.
        """
        self.pipeline = pipeline
        self.metadata = metadata
        threshold = metadata.get("threshold")
        if threshold is None:
            logger.warning(
                "Exported metadata has no threshold; falling back to %.2f", FALLBACK_THRESHOLD
            )
        self.threshold = float(threshold if threshold is not None else FALLBACK_THRESHOLD)
        self.model_version = str(metadata.get("model_version", "unknown"))

    @classmethod
    def load(cls, directory: Path) -> Predictor:
        """Load a predictor from an exported artifact directory.

        Args:
            directory: Path containing `model.joblib` and `metadata.json`.

        Returns:
            The ready predictor.

        Raises:
            FileNotFoundError: If either file is missing.
        """
        model_path = directory / MODEL_FILENAME
        metadata_path = directory / MODEL_METADATA_FILENAME
        for path in (model_path, metadata_path):
            if not path.is_file():
                msg = f"model artifact not found at {path}; run `make export` first"
                raise FileNotFoundError(msg)

        pipeline = joblib.load(model_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        predictor = cls(pipeline, metadata)
        logger.info(
            "Loaded model version %s from %s (threshold %.4f)",
            predictor.model_version,
            directory,
            predictor.threshold,
        )
        return predictor

    @property
    def expected_columns(self) -> list[str]:
        """Feature columns the pipeline was fitted on, in order."""
        features = self.metadata.get("features", {})
        return [*features.get("numeric", []), *features.get("categorical", [])]

    def predict_frame(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Score a frame of records.

        Args:
            frame: One row per record, with the model's feature columns.

        Returns:
            A tuple of (probabilities, binary predictions at the stored threshold).
        """
        probabilities = self.pipeline.predict_proba(frame)[:, 1]
        return probabilities, (probabilities >= self.threshold).astype(int)

    def predict(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Score a list of records.

        Args:
            records: Validated request payloads, one dictionary per person.

        Returns:
            One result dictionary per record, in the same order.

        Raises:
            ValueError: If no records are supplied.
        """
        if not records:
            msg = "no records to score"
            raise ValueError(msg)

        frame = pd.DataFrame(records)
        # Reindex so column order matches training and any absent optional column becomes NaN,
        # which the pipeline's imputer already knows how to handle.
        frame = frame.reindex(columns=self.expected_columns)
        probabilities, predictions = self.predict_frame(frame)

        return [
            {
                "probability": float(probability),
                "prediction": int(prediction),
                "label": POSITIVE_LABEL if prediction else NEGATIVE_LABEL,
                "threshold": self.threshold,
                "model_version": self.model_version,
            }
            for probability, prediction in zip(probabilities, predictions, strict=True)
        ]
