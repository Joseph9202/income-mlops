"""Tests for the drift report.

The traffic these tests analyse is produced by the real service through `simulate_traffic`, so
the record shape the report parses is the one the API actually writes.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import income_mlops.monitoring.drift as drift
import income_mlops.monitoring.psi as psi
import income_mlops.monitoring.simulate_traffic as sim
from income_mlops.config import Config
from income_mlops.data.split import load_split


def _log_path(config: Config) -> Path:
    return config.paths.logs_dir / config.serving.prediction_log_filename


class TestLoadPredictions:
    """Reading the prediction log back."""

    def test_flattens_the_features_out_of_each_record(
        self, monitoring_config: Config, routed_httpx: TestClient
    ) -> None:
        sim.simulate(monitoring_config)
        frame = drift.load_predictions(monitoring_config)
        for column in (*monitoring_config.features.numeric, "probability", "timestamp"):
            assert column in frame.columns

    def test_a_missing_log_names_the_command_that_creates_it(
        self, monitoring_config: Config
    ) -> None:
        with pytest.raises(FileNotFoundError, match="simulate_traffic"):
            drift.load_predictions(monitoring_config)

    def test_an_empty_log_is_rejected(self, monitoring_config: Config) -> None:
        path = _log_path(monitoring_config)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n   \n", encoding="utf-8")
        with pytest.raises(ValueError, match="no usable predictions"):
            drift.load_predictions(monitoring_config)

    def test_malformed_lines_are_skipped_not_fatal(
        self, monitoring_config: Config, routed_httpx: TestClient, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A truncated last line is normal for a log being appended to."""
        sim.simulate(monitoring_config)
        path = _log_path(monitoring_config)
        with path.open("a", encoding="utf-8") as handle:
            handle.write('{"truncated": \n')
            handle.write('{"no_features": true}\n')

        with caplog.at_level("WARNING"):
            frame = drift.load_predictions(monitoring_config)
        assert len(frame) == monitoring_config.monitoring.drift_sample_size
        assert "Skipped 2 malformed lines" in caplog.text


class TestFeatureDrift:
    """The per-feature table."""

    def test_covers_every_model_feature(self, monitoring_config: Config) -> None:
        reference = load_split(monitoring_config, "train")
        table = drift.feature_drift(monitoring_config, reference, reference)
        expected = {*monitoring_config.features.numeric, *monitoring_config.features.categorical}
        assert set(table["feature"]) == expected

    def test_a_population_compared_with_itself_is_stable(self, monitoring_config: Config) -> None:
        reference = load_split(monitoring_config, "train")
        table = drift.feature_drift(monitoring_config, reference, reference)
        assert (table["psi"] == 0.0).all()
        assert (table["status"] == psi.STABLE).all()

    def test_is_sorted_with_the_largest_index_first(self, monitoring_config: Config) -> None:
        reference = load_split(monitoring_config, "train")
        current = load_split(monitoring_config, "test")
        table = drift.feature_drift(monitoring_config, current, reference)
        assert table["psi"].is_monotonic_decreasing

    def test_detects_an_injected_shift(self, monitoring_config: Config) -> None:
        """The simulator's own shift must be visible to the detector."""
        reference = load_split(monitoring_config, "train")
        current, _ = sim.apply_drift(reference, 1.0, monitoring_config.seed)
        table = drift.feature_drift(monitoring_config, current, reference)
        psi_by_feature = dict(zip(table["feature"], table["psi"], strict=True))
        assert psi_by_feature["age"] > psi_by_feature["relationship"]
        assert psi_by_feature["hours_per_week"] > 0.0


class TestProbabilityDrift:
    """The model's own output distribution."""

    def test_is_reported_as_its_own_row(
        self, monitoring_config: Config, routed_httpx: TestClient
    ) -> None:
        sim.simulate(monitoring_config)
        current = drift.load_predictions(monitoring_config)
        reference = drift.reference_probabilities(monitoring_config)
        row = drift.probability_drift(monitoring_config, current, reference)
        assert row["feature"] == drift.PROBABILITY_LABEL
        assert row["kind"] == "output"
        assert row["psi"] >= 0.0

    def test_the_reference_is_out_of_sample(self, monitoring_config: Config) -> None:
        """Scoring `train` would give an optimistic distribution and inflate the index."""
        reference = drift.reference_probabilities(monitoring_config)
        assert len(reference) == len(load_split(monitoring_config, "val"))

    def test_a_missing_export_names_the_command_that_creates_it(
        self, monitoring_config: Config, tmp_path_factory: pytest.TempPathFactory
    ) -> None:
        config = monitoring_config.model_copy(
            update={
                "serving": monitoring_config.serving.model_copy(
                    update={"model_path": tmp_path_factory.mktemp("empty")}
                )
            }
        )
        with pytest.raises(FileNotFoundError, match="make export"):
            drift.reference_probabilities(config)


class TestReport:
    """The rendered markdown."""

    @pytest.fixture
    def rendered(self, monitoring_config: Config, routed_httpx: TestClient) -> str:
        sim.simulate(monitoring_config)
        current = drift.load_predictions(monitoring_config)
        reference = load_split(monitoring_config, "train")
        features = drift.feature_drift(monitoring_config, current, reference)
        output = drift.probability_drift(
            monitoring_config, current, drift.reference_probabilities(monitoring_config)
        )
        return drift.build_report(monitoring_config, features, output, current)

    def test_lists_every_feature_and_the_output(self, rendered: str) -> None:
        for column in (
            "age",
            "capital_gain",
            "native_country",
            drift.PROBABILITY_LABEL,
        ):
            assert f"`{column}`" in rendered

    def test_states_the_thresholds_it_applied(
        self, rendered: str, monitoring_config: Config
    ) -> None:
        assert str(monitoring_config.monitoring.psi_watch_threshold) in rendered
        assert str(monitoring_config.monitoring.psi_drift_threshold) in rendered

    def test_explains_why_deciles_were_not_used(self, rendered: str) -> None:
        """The binning is unusual; a reader must be able to find out why."""
        assert "capital_gain" in rendered
        assert "single bin" in rendered

    def test_warns_about_the_noise_floor(self, rendered: str) -> None:
        """A reader must know the index is not zero when nothing has changed."""
        assert "noise floor" in rendered

    def test_says_it_does_not_measure_accuracy(self, rendered: str) -> None:
        assert "accuracy" in rendered

    def test_reports_how_many_predictions_it_read(
        self, rendered: str, monitoring_config: Config
    ) -> None:
        assert str(monitoring_config.monitoring.drift_sample_size) in rendered


class TestRunDrift:
    """The whole step."""

    def test_writes_the_report_and_returns_every_row(
        self, monitoring_config: Config, routed_httpx: TestClient
    ) -> None:
        sim.simulate(monitoring_config)
        table = drift.run_drift(monitoring_config)

        path = monitoring_config.paths.reports_dir / drift.REPORT_FILENAME
        assert path.is_file()
        assert path.read_text(encoding="utf-8").startswith("# Drift report")

        expected = len(monitoring_config.features.numeric) + len(
            monitoring_config.features.categorical
        )
        assert len(table) == expected + 1
        assert table.iloc[-1]["feature"] == drift.PROBABILITY_LABEL

    def test_every_status_is_a_known_light(
        self, monitoring_config: Config, routed_httpx: TestClient
    ) -> None:
        sim.simulate(monitoring_config)
        table = drift.run_drift(monitoring_config)
        assert set(table["status"]) <= {psi.STABLE, psi.WATCH, psi.DRIFT}

    def test_main_builds_the_report(
        self, monitoring_config: Config, routed_httpx: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`make drift` invokes this entry point."""
        sim.simulate(monitoring_config)
        monkeypatch.setattr("income_mlops.monitoring.drift.load_config", lambda: monitoring_config)
        drift.main()
        assert (monitoring_config.paths.reports_dir / drift.REPORT_FILENAME).is_file()


def test_the_log_the_api_writes_is_the_log_the_report_reads(
    monitoring_config: Config, routed_httpx: TestClient
) -> None:
    """Pin the contract between the two halves of Phase 10.

    `serving/app.py` chooses the record's field names and `monitoring/drift.py` depends on them;
    nothing else would fail if one of them changed.
    """
    sim.simulate(monitoring_config)
    first = json.loads(_log_path(monitoring_config).read_text(encoding="utf-8").splitlines()[0])
    assert {"timestamp", "probability", "model_version", "features"} <= set(first)

    frame = drift.load_predictions(monitoring_config)
    assert isinstance(frame, pd.DataFrame)
    assert set(first["features"]) <= set(frame.columns)
