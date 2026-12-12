"""Layout of the exported model artifact.

These names are shared by the exporter, which writes the directory, and the serving predictor,
which reads it. They live in their own module so the serving code does not have to import
`models.export` — and with it MLflow — just to learn two filenames.
"""

from __future__ import annotations

from typing import Final

#: The fitted sklearn pipeline, written with joblib.
MODEL_FILENAME: Final = "model.joblib"

#: Registry version, decision threshold, test metrics and data hashes.
MODEL_METADATA_FILENAME: Final = "metadata.json"
