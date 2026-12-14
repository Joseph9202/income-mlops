"""Compare recorded traffic against the training population and report the drift.

Reads the prediction log the API appends to, bins every model feature with the reference
binning from `psi.py`, and writes `reports/drift_report.md` with a traffic light per feature.

Two choices worth stating:

- **Features are compared against `train`**, the population the model was fitted on, because
  that is what the preprocessor's imputation and one-hot vocabulary were learned from.
- **Predicted probabilities are compared against `val`, not `train`.** Scoring the training
  split gives an in-sample, over-confident distribution; a production-like score distribution
  would differ from it even with no drift at all, and the index would report that artefact as
  drift. The validation split is out-of-sample and was already spent on threshold selection,
  so it costs nothing here. `test` is not touched.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from income_mlops.artifact import MODEL_FILENAME
from income_mlops.config import Config, load_config, resolve_path
from income_mlops.data.split import load_split
from income_mlops.logging_setup import setup_logging
from income_mlops.monitoring import psi as psi_module
from income_mlops.serving.predictor import Predictor

logger = logging.getLogger(__name__)

REPORT_FILENAME = "drift_report.md"
PROBABILITY_LABEL = "predicted_probability"

_LIGHTS = {
    psi_module.STABLE: "🟢 stable",
    psi_module.WATCH: "🟡 watch",
    psi_module.DRIFT: "🔴 drift",
}


def load_predictions(config: Config) -> pd.DataFrame:
    """Read the API's prediction log into a frame.

    Args:
        config: Validated project configuration.

    Returns:
        One row per logged prediction, with the feature columns flattened out of the nested
        ``features`` object and the model's ``probability`` kept alongside.

    Raises:
        FileNotFoundError: If the log does not exist.
        ValueError: If the log holds no usable records.
    """
    path = resolve_path(config.paths.logs_dir) / config.serving.prediction_log_filename
    if not path.is_file():
        msg = (
            f"no prediction log at {path}. Start the API (`make serve` or `make docker-up`) and "
            f"run `python -m income_mlops.monitoring.simulate_traffic` first."
        )
        raise FileNotFoundError(msg)

    rows: list[dict[str, Any]] = []
    malformed = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            features = record["features"]
        except (json.JSONDecodeError, KeyError, TypeError):
            malformed += 1
            continue
        rows.append(
            {
                **features,
                "timestamp": record.get("timestamp"),
                "probability": record.get("probability"),
                "model_version": record.get("model_version"),
            }
        )
    if malformed:
        logger.warning("Skipped %d malformed lines in %s", malformed, path)
    if not rows:
        msg = f"{path} holds no usable predictions"
        raise ValueError(msg)

    logger.info("Read %d predictions from %s", len(rows), path)
    return pd.DataFrame(rows)


def reference_probabilities(config: Config) -> pd.Series:
    """Score the validation split with the exported model.

    Args:
        config: Validated project configuration.

    Returns:
        The model's predicted probabilities on `val`.

    Raises:
        FileNotFoundError: If the model has not been exported.
    """
    directory = resolve_path(config.serving.model_path)
    if not (directory / MODEL_FILENAME).is_file():
        msg = f"no exported model at {directory}. Run `make export` first."
        raise FileNotFoundError(msg)
    predictor = Predictor.load(directory)
    frame = load_split(config, "val")
    probabilities, _ = predictor.predict_frame(frame.loc[:, predictor.expected_columns])
    return pd.Series(probabilities, name=PROBABILITY_LABEL)


def feature_drift(config: Config, current: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Compute the index for every model feature.

    Args:
        config: Validated project configuration.
        current: Recorded traffic, one row per prediction.
        reference: The training population.

    Returns:
        A frame with one row per feature: its kind, bin count, index and traffic light,
        sorted with the largest index first.
    """
    bins = config.monitoring.psi_bins
    rows: list[dict[str, Any]] = []

    for column in config.features.numeric:
        binning = psi_module.build_numeric_binning(reference[column].to_numpy(dtype=float), bins)
        expected = psi_module.shares(
            psi_module.label_numeric(reference[column].to_numpy(dtype=float), binning)
        )
        actual = psi_module.shares(
            psi_module.label_numeric(current[column].to_numpy(dtype=float), binning)
        )
        rows.append(_row(column, "numeric", expected, actual, config))

    for column in config.features.categorical:
        expected = psi_module.shares(psi_module.label_categorical(reference[column]))
        actual = psi_module.shares(psi_module.label_categorical(current[column]))
        rows.append(_row(column, "categorical", expected, actual, config))

    return pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)


def probability_drift(
    config: Config, current: pd.DataFrame, reference: pd.Series
) -> dict[str, Any]:
    """Compute the index for the model's own output distribution.

    A model can look stable on every input while its scores move, so this is reported next to
    the features rather than instead of them.

    Args:
        config: Validated project configuration.
        current: Recorded traffic, including a ``probability`` column.
        reference: Out-of-sample reference probabilities.

    Returns:
        The same row shape as the feature table.
    """
    binning = psi_module.build_numeric_binning(
        reference.to_numpy(dtype=float), config.monitoring.psi_bins
    )
    expected = psi_module.shares(psi_module.label_numeric(reference.to_numpy(float), binning))
    actual = psi_module.shares(
        psi_module.label_numeric(current["probability"].to_numpy(dtype=float), binning)
    )
    return _row(PROBABILITY_LABEL, "output", expected, actual, config)


def _row(
    name: str,
    kind: str,
    expected: dict[str, float],
    actual: dict[str, float],
    config: Config,
) -> dict[str, Any]:
    """Assemble one report row from two share mappings."""
    value = psi_module.population_stability_index(expected, actual)
    status = psi_module.classify(
        value,
        config.monitoring.psi_watch_threshold,
        config.monitoring.psi_drift_threshold,
    )
    return {
        "feature": name,
        "kind": kind,
        "bins": len(set(expected) | set(actual)),
        "psi": value,
        "status": status,
    }


def _table(frame: pd.DataFrame) -> str:
    """Render the drift table as markdown."""
    lines = [
        "| Feature | Kind | Bins | PSI | Status |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for row in frame.itertuples(index=False):
        light = _LIGHTS[str(row.status)]
        lines.append(f"| `{row.feature}` | {row.kind} | {row.bins} | {row.psi:.4f} | {light} |")
    return "\n".join(lines)


def build_report(
    config: Config,
    features: pd.DataFrame,
    output: dict[str, Any],
    current: pd.DataFrame,
) -> str:
    """Render the drift report.

    Args:
        config: Validated project configuration.
        features: Per-feature drift table.
        output: Drift of the predicted probability.
        current: The recorded traffic the report describes.

    Returns:
        The report as markdown.
    """
    combined = pd.concat([features, pd.DataFrame([output])], ignore_index=True)
    worst = combined.sort_values("psi", ascending=False).iloc[0]
    drifted = combined.loc[combined["status"] == psi_module.DRIFT, "feature"].tolist()
    watched = combined.loc[combined["status"] == psi_module.WATCH, "feature"].tolist()

    verdict = (
        f"**{len(drifted)} feature(s) drifted** and {len(watched)} on watch."
        if drifted
        else (
            f"No feature crossed the drift threshold; {len(watched)} on watch."
            if watched
            else "Every monitored distribution is stable."
        )
    )
    timestamps = current["timestamp"].dropna()
    window = f"{timestamps.min()} to {timestamps.max()}" if not timestamps.empty else "not recorded"
    versions = sorted(current["model_version"].dropna().unique().tolist())

    return f"""# Drift report

Generated {datetime.now(UTC).isoformat(timespec="seconds")}.

{verdict} The largest index is `{worst["feature"]}` at **{worst["psi"]:.4f}**
({_LIGHTS[worst["status"]]}).

| | |
| --- | --- |
| Predictions analysed | {len(current)} |
| Window | {window} |
| Model version(s) | {", ".join(versions) if versions else "not recorded"} |
| Reference (features) | `train` split, {config.data.openml_name} v{config.data.openml_version} |
| Reference (probabilities) | `val` split, scored with the exported model |
| Thresholds | watch ≥ {config.monitoring.psi_watch_threshold}, \
drift ≥ {config.monitoring.psi_drift_threshold} |

## Traffic light

{_table(features)}

## Model output

The score distribution is reported separately: inputs can look stable while the model's own
output moves, and the opposite is just as possible.

{_table(pd.DataFrame([output]))}

## How the bins were chosen

Decile binning is unusable on this dataset. Four of the five numeric features produce duplicate
decile edges on `train`, and `capital_gain` — the model's most important feature by permutation
importance — collapses to a single bin, whose share is 100 % in every period by construction.
Its index would be exactly 0 however far the feature drifted.

So any value holding at least `1 / {config.monitoring.psi_bins}` of the reference is given a bin
of its own, and the remaining values are split by quantiles across the bins that are left. That
leaves `capital_gain` with one bin for its 91.9 % zeros and the rest covering the non-zero tail,
which makes a change in how often gains are reported visible. Missing values are their own
category rather than being dropped, because Phase 2 found missingness itself to be informative.

## Reading this report

PSI answers "has the population moved", not "has the model got worse". A drifted feature is a
prompt to check whether the relationship it had with the target still holds — on labelled data,
once labels arrive. Nothing here observes an outcome, so none of it measures accuracy.

**The index has a noise floor that depends on the sample size, and it is not negligible.**
Resampling undrifted records 20 times at each size gives, against `train`:

| Records | `native_country` noise (p50 / p95) | injected shift in `hours_per_week` |
| ---: | ---: | ---: |
| 500 | 0.177 / 0.233 | 0.177 |
| 2 000 | 0.036 / 0.047 | 0.152 |

At 500 records the 41 categories of `native_country` alone produce a median index of 0.177 with
**no drift injected at all** — above the watch threshold and nearly at the drift threshold, so
the monitor would raise a false alarm every run. `monitoring.drift_sample_size` is therefore
{config.monitoring.drift_sample_size}, not 500. A high-cardinality feature reported near the
threshold on a small sample is far more likely to be sampling noise than a population change.

The converse also holds: **a feature can sit far above its own noise floor and still read
"stable"**. Shifting 30 % of records by +15 years moves `age` to roughly 0.07 — fifteen times
its 0.005 noise floor at this sample size, yet below the 0.1 watch line. The 0.1 / 0.25 pair is
industry convention from credit scoring, not a property of this dataset, so a feature's index is
worth reading against its noise floor as well as against the fixed thresholds.
"""


def write_report(config: Config, report: str) -> Path:
    """Write the report to the configured reports directory.

    Args:
        config: Validated project configuration.
        report: The rendered markdown.

    Returns:
        The path written.
    """
    directory = resolve_path(config.paths.reports_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / REPORT_FILENAME
    path.write_text(report, encoding="utf-8")
    logger.info("Wrote %s", path)
    return path


def run_drift(config: Config) -> pd.DataFrame:
    """Build the drift report from the recorded prediction log.

    Args:
        config: Validated project configuration.

    Returns:
        The combined drift table, features first and the model output last.
    """
    current = load_predictions(config)
    reference = load_split(config, "train")
    features = feature_drift(config, current, reference)
    output = probability_drift(config, current, reference_probabilities(config))

    for row in features.itertuples(index=False):
        logger.info("%-16s psi=%.4f -> %s", row.feature, row.psi, row.status)
    logger.info("%-16s psi=%.4f -> %s", output["feature"], output["psi"], output["status"])

    write_report(config, build_report(config, features, output, current))
    return pd.concat([features, pd.DataFrame([output])], ignore_index=True)


def main() -> None:
    """CLI entry point: build the drift report."""
    setup_logging()
    run_drift(load_config())


if __name__ == "__main__":
    main()
