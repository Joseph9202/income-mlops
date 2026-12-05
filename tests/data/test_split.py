"""Tests for the stratified split and its reproducibility metadata."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from income_mlops.config import Config
from income_mlops.data.split import (
    METADATA_FILENAME,
    SPLIT_NAMES,
    build_metadata,
    file_sha256,
    load_split,
    run_split,
    split_frame,
    write_splits,
)
from tests.data.conftest import make_adult_frame


@pytest.fixture
def local_config(default_config: Config, tmp_path: Path, adult_frame: pd.DataFrame) -> Config:
    """The default config redirected to a temporary data directory, with raw data in place."""
    config = default_config.model_copy(
        update={
            "paths": default_config.paths.model_copy(
                update={"raw_dir": tmp_path / "raw", "processed_dir": tmp_path / "processed"}
            )
        }
    )
    config.raw_data_path.parent.mkdir(parents=True, exist_ok=True)
    adult_frame.to_parquet(config.raw_data_path, index=False)
    return config


def test_split_sizes_match_configuration(
    adult_frame: pd.DataFrame, default_config: Config
) -> None:
    frame = make_adult_frame(n_rows=1000)
    splits = split_frame(frame, default_config)
    assert set(splits) == set(SPLIT_NAMES)
    assert sum(len(part) for part in splits.values()) == len(frame)
    assert len(splits["train"]) == pytest.approx(700, abs=2)
    assert len(splits["val"]) == pytest.approx(150, abs=2)
    assert len(splits["test"]) == pytest.approx(150, abs=2)


def test_split_is_stratified(default_config: Config) -> None:
    frame = make_adult_frame(n_rows=2000)
    target = default_config.features.target
    overall = float(frame[target].mean())
    for part in split_frame(frame, default_config).values():
        assert float(part[target].mean()) == pytest.approx(overall, abs=0.02)


def test_split_is_deterministic_for_a_given_seed(default_config: Config) -> None:
    frame = make_adult_frame(n_rows=500)
    first = split_frame(frame, default_config)
    second = split_frame(frame, default_config)
    for name in SPLIT_NAMES:
        pd.testing.assert_frame_equal(first[name], second[name])


def test_different_seeds_produce_different_splits(default_config: Config) -> None:
    frame = make_adult_frame(n_rows=500)
    other = default_config.model_copy(update={"seed": 7})
    assert not split_frame(frame, default_config)["test"].equals(split_frame(frame, other)["test"])


def test_splits_are_disjoint(default_config: Config) -> None:
    frame = make_adult_frame(n_rows=600).reset_index(names="row_id")
    config = default_config
    splits = split_frame(frame, config)
    ids = {name: set(part["row_id"]) for name, part in splits.items()}
    assert not ids["train"] & ids["val"]
    assert not ids["train"] & ids["test"]
    assert not ids["val"] & ids["test"]
    assert len(ids["train"] | ids["val"] | ids["test"]) == len(frame)


def test_file_sha256_matches_hashlib(tmp_path: Path) -> None:
    import hashlib

    path = tmp_path / "blob.bin"
    payload = b"income-mlops" * 1000
    path.write_bytes(payload)
    assert file_sha256(path) == hashlib.sha256(payload).hexdigest()


def test_run_split_writes_parquets_and_metadata(local_config: Config) -> None:
    paths = run_split(local_config)
    assert set(paths) == set(SPLIT_NAMES)
    for path in paths.values():
        assert path.is_file()

    metadata_path = local_config.processed_path("train").parent / METADATA_FILENAME
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    assert metadata["seed"] == local_config.seed
    assert metadata["stratified"] is True
    assert metadata["total_rows"] == sum(
        metadata["splits"][name]["rows"] for name in SPLIT_NAMES
    )
    for name in SPLIT_NAMES:
        entry = metadata["splits"][name]
        assert entry["sha256"] == file_sha256(paths[name])
        assert 0.0 < entry["prevalence"] < 1.0
        assert entry["rows"] > 0


def test_metadata_hash_changes_when_data_changes(
    local_config: Config, adult_frame: pd.DataFrame
) -> None:
    splits = {"train": adult_frame.head(50), "val": adult_frame.head(20), "test": adult_frame.tail(20)}
    paths = write_splits(splits, local_config)
    first = build_metadata(splits, paths, local_config)

    altered = {**splits, "train": adult_frame.head(60)}
    paths = write_splits(altered, local_config)
    second = build_metadata(altered, paths, local_config)

    assert first["splits"]["train"]["sha256"] != second["splits"]["train"]["sha256"]  # type: ignore[index]


def test_load_split_round_trips(local_config: Config) -> None:
    run_split(local_config)
    train = load_split(local_config, "train")
    assert len(train) > 0
    assert local_config.features.target in train.columns


def test_load_split_rejects_unknown_name(local_config: Config) -> None:
    with pytest.raises(ValueError, match="unknown split"):
        load_split(local_config, "holdout")


def test_load_split_reports_missing_file(local_config: Config) -> None:
    with pytest.raises(FileNotFoundError, match="run `make data`"):
        load_split(local_config, "train")


def test_run_split_rejects_invalid_raw_data(local_config: Config) -> None:
    """The contract runs before splitting, so corrupt raw data stops the pipeline."""
    frame = make_adult_frame(n_rows=100)
    frame.loc[0, "age"] = 999
    frame.to_parquet(local_config.raw_data_path, index=False)
    from pandera.errors import SchemaErrors

    with pytest.raises(SchemaErrors):
        run_split(local_config)
