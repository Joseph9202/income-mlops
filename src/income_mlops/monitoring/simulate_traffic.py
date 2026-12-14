"""Send traffic to a running API so the drift report has something to read.

The service appends one JSON line per prediction to ``logs/predictions.jsonl``; this module
produces those lines by posting real requests over HTTP, rather than writing the file directly,
so the monitoring input is exactly what production would have recorded.

A configurable fraction of the records is shifted on purpose — older people working longer
hours — which gives the report a visible signal instead of a page of zeros. The shifts are
clipped to the ranges the pandera contract allows, so the API accepts them: a request rejected
with 422 never reaches the prediction log, and the drift that was meant to be injected would
quietly disappear.

**The labels are never read.** Only feature columns are sent, so using the held-out split as a
traffic source takes no decision from it and leaves the test-set discipline intact.
"""

from __future__ import annotations

import logging

import httpx
import pandas as pd

from income_mlops.config import Config, load_config
from income_mlops.data.schema import ADULT_SCHEMA
from income_mlops.data.split import load_split
from income_mlops.logging_setup import setup_logging

logger = logging.getLogger(__name__)

# How the drifted slice is shifted. Both are deliberately coarse: the point is to make the
# report demonstrate a detection, not to model a plausible population change.
AGE_SHIFT = 15
HOURS_SHIFT = 10


def _contract_bounds(column: str) -> tuple[float, float]:
    """Read a column's allowed range from the pandera contract.

    Args:
        column: Feature name.

    Returns:
        The inclusive ``(minimum, maximum)`` the schema accepts.

    Raises:
        KeyError: If the column has no range check in the contract.
    """
    checks = ADULT_SCHEMA.columns[column].checks
    bounds: dict[str, float] = {}
    for check in checks:
        stats = check.statistics or {}
        for key in ("min_value", "max_value"):
            if key in stats:
                bounds[key] = float(stats[key])
    if "min_value" not in bounds or "max_value" not in bounds:
        msg = f"{column} has no range check in the data contract"
        raise KeyError(msg)
    return bounds["min_value"], bounds["max_value"]


def apply_drift(frame: pd.DataFrame, fraction: float, seed: int) -> tuple[pd.DataFrame, int]:
    """Shift a fraction of the records so the report has a signal to find.

    Args:
        frame: Records to send, feature columns only.
        fraction: Share of rows to shift, between 0 and 1.
        seed: Seed for choosing which rows are shifted.

    Returns:
        The frame with the shift applied, and how many rows were shifted.
    """
    shifted = frame.copy()
    count = round(len(frame) * fraction)
    if count == 0:
        return shifted, 0

    chosen = shifted.sample(n=count, random_state=seed).index
    for column, shift in (("age", AGE_SHIFT), ("hours_per_week", HOURS_SHIFT)):
        low, high = _contract_bounds(column)
        shifted.loc[chosen, column] = (
            (shifted.loc[chosen, column] + shift).clip(lower=low, upper=high).astype(int)
        )
    logger.info(
        "Shifted %d of %d records: age +%d, hours_per_week +%d (clipped to the contract)",
        count,
        len(frame),
        AGE_SHIFT,
        HOURS_SHIFT,
    )
    return shifted, count


def build_traffic(config: Config, split: str = "test") -> tuple[pd.DataFrame, int]:
    """Sample records from a split and shift part of them.

    Args:
        config: Validated project configuration.
        split: Which processed split to draw from.

    Returns:
        The records to post, and how many of them were shifted.
    """
    frame = load_split(config, split)
    columns = [*config.features.numeric, *config.features.categorical]
    sample_size = min(config.monitoring.drift_sample_size, len(frame))
    sample = frame.loc[:, columns].sample(n=sample_size, random_state=config.seed)
    return apply_drift(sample, config.monitoring.drift_fraction, config.seed)


def _records(frame: pd.DataFrame) -> list[dict[str, object]]:
    """Convert a frame to JSON-serialisable records the API schema accepts."""
    payload = frame.astype(object).where(pd.notna(frame), None)
    return [
        {
            str(key): (int(value) if isinstance(value, bool | int) else value)
            for key, value in row.items()
        }
        for row in payload.to_dict(orient="records")
    ]


def send_traffic(config: Config, frame: pd.DataFrame, *, timeout: float = 30.0) -> int:
    """Post the records to the API in batches.

    Args:
        config: Validated project configuration.
        frame: Records to send.
        timeout: Per-request timeout in seconds.

    Returns:
        How many predictions the API returned.

    Raises:
        httpx.HTTPError: If the API is unreachable or rejects a batch.
    """
    url = config.monitoring.api_url.rstrip("/")
    records = _records(frame)
    batch_size = config.serving.max_batch_size
    sent = 0
    with httpx.Client(base_url=url, timeout=timeout) as client:
        health = client.get("/health")
        health.raise_for_status()
        if not health.json().get("model_loaded"):
            msg = f"the API at {url} is running without a model loaded"
            raise httpx.HTTPError(msg)

        for start in range(0, len(records), batch_size):
            chunk = records[start : start + batch_size]
            response = client.post("/predict/batch", json={"records": chunk})
            response.raise_for_status()
            sent += int(response.json()["count"])
            logger.info("Sent %d records, %d predictions so far", len(chunk), sent)
    return sent


def simulate(config: Config, split: str = "test") -> int:
    """Build traffic, send it, and report how much arrived.

    Args:
        config: Validated project configuration.
        split: Which processed split to draw records from.

    Returns:
        How many predictions the API returned.
    """
    frame, shifted = build_traffic(config, split)
    sent = send_traffic(config, frame)
    logger.info(
        "Simulated %d requests against %s (%d shifted)",
        sent,
        config.monitoring.api_url,
        shifted,
    )
    return sent


def main() -> None:
    """CLI entry point: send simulated traffic to the configured API."""
    setup_logging()
    simulate(load_config())


if __name__ == "__main__":
    main()
