"""Tests for the traffic simulator."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import income_mlops.monitoring.simulate_traffic as sim
from income_mlops.config import Config
from income_mlops.data.split import load_split


class TestContractBounds:
    """Reading the allowed ranges out of the pandera contract."""

    def test_reads_the_range_from_the_schema(self) -> None:
        assert sim._contract_bounds("age") == (17.0, 90.0)

    def test_a_column_without_a_range_check_is_rejected(self) -> None:
        with pytest.raises(KeyError, match="no range check"):
            sim._contract_bounds("workclass")


class TestApplyDrift:
    """Shifting part of the traffic."""

    def test_shifts_the_requested_fraction(self, monitoring_config: Config) -> None:
        frame = load_split(monitoring_config, "test")
        shifted, count = sim.apply_drift(frame, 0.25, monitoring_config.seed)
        assert count == round(len(frame) * 0.25)
        changed = (shifted["age"] != frame["age"]).sum()
        assert 0 < changed <= count

    def test_a_zero_fraction_changes_nothing(self, monitoring_config: Config) -> None:
        frame = load_split(monitoring_config, "test")
        shifted, count = sim.apply_drift(frame, 0.0, monitoring_config.seed)
        assert count == 0
        assert shifted.equals(frame)

    def test_the_original_frame_is_not_mutated(self, monitoring_config: Config) -> None:
        frame = load_split(monitoring_config, "test")
        before = frame["age"].tolist()
        sim.apply_drift(frame, 1.0, monitoring_config.seed)
        assert frame["age"].tolist() == before

    def test_shifts_stay_inside_the_contract(self, monitoring_config: Config) -> None:
        """A 422 never reaches the prediction log, so injected drift must stay valid.

        Every record is shifted here, which pushes the oldest people past the schema's maximum
        age of 90 unless the shift is clipped.
        """
        frame = load_split(monitoring_config, "test")
        shifted, _ = sim.apply_drift(frame, 1.0, monitoring_config.seed)
        age_low, age_high = sim._contract_bounds("age")
        hours_low, hours_high = sim._contract_bounds("hours_per_week")
        assert shifted["age"].between(age_low, age_high).all()
        assert shifted["hours_per_week"].between(hours_low, hours_high).all()

    def test_clipping_is_actually_exercised(self, monitoring_config: Config) -> None:
        """Guard the guard: if no record needed clipping the test above proves nothing."""
        frame = load_split(monitoring_config, "test")
        assert (frame["age"] + sim.AGE_SHIFT > sim._contract_bounds("age")[1]).any()


class TestBuildTraffic:
    """Choosing which records to send."""

    def test_sends_only_feature_columns(self, monitoring_config: Config) -> None:
        frame, _ = sim.build_traffic(monitoring_config)
        expected = [*monitoring_config.features.numeric, *monitoring_config.features.categorical]
        assert list(frame.columns) == expected

    def test_the_target_is_never_included(self, monitoring_config: Config) -> None:
        """Test-set discipline: the simulator reads features, never labels."""
        frame, _ = sim.build_traffic(monitoring_config)
        assert monitoring_config.features.target not in frame.columns
        for column in monitoring_config.features.sensitive:
            assert column not in frame.columns

    def test_is_capped_by_the_split_size(self, monitoring_config: Config) -> None:
        config = monitoring_config.model_copy(
            update={
                "monitoring": monitoring_config.monitoring.model_copy(
                    update={"drift_sample_size": 10_000}
                )
            }
        )
        frame, _ = sim.build_traffic(config)
        assert len(frame) == len(load_split(config, "test"))

    def test_is_reproducible(self, monitoring_config: Config) -> None:
        first, _ = sim.build_traffic(monitoring_config)
        second, _ = sim.build_traffic(monitoring_config)
        assert first.equals(second)


class TestSendTraffic:
    """Posting the records to a running service."""

    def test_posts_every_record_and_logs_them(
        self, monitoring_config: Config, routed_httpx: TestClient
    ) -> None:
        sent = sim.simulate(monitoring_config)
        assert sent == monitoring_config.monitoring.drift_sample_size

        log = monitoring_config.paths.logs_dir / monitoring_config.serving.prediction_log_filename
        assert len(log.read_text(encoding="utf-8").splitlines()) == sent

    def test_splits_into_batches_the_api_accepts(
        self, monitoring_config: Config, routed_httpx: TestClient
    ) -> None:
        """120 records over a batch limit of 50 must not be sent as one rejected request."""
        assert (
            monitoring_config.monitoring.drift_sample_size
            > monitoring_config.serving.max_batch_size
        )
        frame, _ = sim.build_traffic(monitoring_config)
        assert sim.send_traffic(monitoring_config, frame) == len(frame)

    def test_a_service_without_a_model_is_refused(
        self, monitoring_config: Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import httpx

        class _Degraded:
            def __enter__(self) -> _Degraded:
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def get(self, url: str, **_: object) -> httpx.Response:
                return httpx.Response(
                    200,
                    json={"status": "degraded", "model_loaded": False},
                    request=httpx.Request("GET", url),
                )

            def post(self, url: str, **_: object) -> httpx.Response:  # pragma: no cover
                raise AssertionError("must not post without a model")

        monkeypatch.setattr(
            "income_mlops.monitoring.simulate_traffic.httpx.Client", lambda **_: _Degraded()
        )
        frame, _ = sim.build_traffic(monitoring_config)
        with pytest.raises(httpx.HTTPError, match="without a model loaded"):
            sim.send_traffic(monitoring_config, frame)


def test_main_runs_the_simulation(
    monitoring_config: Config, routed_httpx: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`make drift` invokes this entry point, so a rename must fail a test."""
    monkeypatch.setattr(
        "income_mlops.monitoring.simulate_traffic.load_config", lambda: monitoring_config
    )
    sim.main()
    log = monitoring_config.paths.logs_dir / monitoring_config.serving.prediction_log_filename
    assert log.is_file()
