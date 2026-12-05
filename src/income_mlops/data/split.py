"""Split the ingested dataset into train / validation / test parquet files.

The split is stratified on the target and driven by the configured seed, so it is identical on
every machine. ``split_metadata.json`` records sizes, prevalence and a SHA-256 of each file,
which makes it possible to prove later that a model was trained on exactly this data.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import pandas as pd
from sklearn.model_selection import train_test_split

from income_mlops.config import Config, load_config, resolve_path
from income_mlops.data.ingest import load_raw
from income_mlops.data.schema import validate_frame
from income_mlops.logging_setup import get_logger, setup_logging

logger = get_logger(__name__)

SPLIT_NAMES: Final = ("train", "val", "test")
METADATA_FILENAME: Final = "split_metadata.json"


def file_sha256(path: Path, *, chunk_size: int = 1 << 20) -> str:
    """Compute the SHA-256 digest of a file.

    Args:
        path: File to hash.
        chunk_size: Read size in bytes, so large files are not loaded into memory.

    Returns:
        The hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def split_frame(frame: pd.DataFrame, config: Config) -> dict[str, pd.DataFrame]:
    """Split a frame into train / validation / test parts.

    Uses two successive stratified splits: first the test part is carved out, then the remainder
    is divided into train and validation, so the final proportions match the configuration.

    Args:
        frame: Validated full dataset.
        config: Validated project configuration.

    Returns:
        A mapping of split name to frame, in train/val/test order.
    """
    target = config.features.target
    split_config = config.split
    labels = frame[target] if split_config.stratify else None

    train_val, test = train_test_split(
        frame,
        test_size=split_config.test_size,
        random_state=config.seed,
        stratify=labels,
        shuffle=True,
    )

    # The validation share is relative to what is left after removing the test part.
    val_share = split_config.val_size / (split_config.train_size + split_config.val_size)
    train, val = train_test_split(
        train_val,
        test_size=val_share,
        random_state=config.seed,
        stratify=train_val[target] if split_config.stratify else None,
        shuffle=True,
    )

    splits = {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }
    for name, part in splits.items():
        logger.info(
            "Split %-5s: %6d rows (%.1f%%), prevalence %.4f",
            name,
            len(part),
            100 * len(part) / len(frame),
            float(part[target].mean()),
        )
    return splits


def build_metadata(
    splits: dict[str, pd.DataFrame],
    paths: dict[str, Path],
    config: Config,
) -> dict[str, object]:
    """Assemble the reproducibility metadata for a set of splits.

    Args:
        splits: Mapping of split name to frame.
        paths: Mapping of split name to the written parquet path.
        config: Validated project configuration.

    Returns:
        A JSON-serialisable dictionary.
    """
    target = config.features.target
    total = sum(len(part) for part in splits.values())
    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": config.seed,
        "stratified": config.split.stratify,
        "source": {
            "openml_name": config.data.openml_name,
            "openml_version": config.data.openml_version,
            "sample_rows": config.data.sample_rows,
            "raw_file": config.raw_data_path.name,
            "raw_sha256": file_sha256(config.raw_data_path),
        },
        "total_rows": total,
        "splits": {
            name: {
                "file": paths[name].name,
                "rows": len(part),
                "share": round(len(part) / total, 6),
                "positives": int(part[target].sum()),
                "prevalence": round(float(part[target].mean()), 6),
                "sha256": file_sha256(paths[name]),
            }
            for name, part in splits.items()
        },
    }


def write_splits(splits: dict[str, pd.DataFrame], config: Config) -> dict[str, Path]:
    """Write each split to parquet.

    Args:
        splits: Mapping of split name to frame.
        config: Validated project configuration.

    Returns:
        A mapping of split name to the written path.
    """
    paths: dict[str, Path] = {}
    for name, part in splits.items():
        path = config.processed_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        part.to_parquet(path, index=False)
        paths[name] = path
        logger.info("Wrote %s to %s", name, path)
    return paths


def run_split(config: Config) -> dict[str, Path]:
    """Validate the raw data, split it and persist the splits plus their metadata.

    Args:
        config: Validated project configuration.

    Returns:
        A mapping of split name to the written parquet path.
    """
    frame = validate_frame(load_raw(config), name="raw")
    splits = split_frame(frame, config)
    for name, part in splits.items():
        validate_frame(part, name=name)

    paths = write_splits(splits, config)
    metadata = build_metadata(splits, paths, config)
    metadata_path = resolve_path(config.paths.processed_dir) / METADATA_FILENAME
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote split metadata to %s", metadata_path)
    return paths


def load_split(config: Config, split: str) -> pd.DataFrame:
    """Read one processed split.

    Args:
        config: Validated project configuration.
        split: One of ``train``, ``val`` or ``test``.

    Returns:
        The split as a frame.

    Raises:
        ValueError: If ``split`` is not a known split name.
        FileNotFoundError: If the split has not been generated yet.
    """
    if split not in SPLIT_NAMES:
        msg = f"unknown split '{split}'; expected one of {SPLIT_NAMES}"
        raise ValueError(msg)
    path = config.processed_path(split)
    if not path.is_file():
        msg = f"split '{split}' not found at {path}; run `make data` first"
        raise FileNotFoundError(msg)
    frame: pd.DataFrame = pd.read_parquet(path)
    return frame


def main() -> None:
    """CLI entry point: split the ingested dataset."""
    setup_logging()
    config = load_config()
    paths = run_split(config)
    logger.info("Split complete: %s", ", ".join(str(path) for path in paths.values()))


if __name__ == "__main__":
    main()
