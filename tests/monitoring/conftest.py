"""Fixtures for the drift monitoring tests.

The whole monitoring path is exercised against the real API: `simulate_traffic` posts through a
`TestClient`, the service writes its prediction log, and `drift` reads that log back. Only the
transport is substituted, so the record format the report depends on is the one the app really
writes rather than one the tests invent.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from income_mlops.config import Config
from tests.api.conftest import exported_model  # noqa: F401  (re-exported as a fixture)
from tests.data.conftest import make_adult_frame


@pytest.fixture
def monitoring_config(default_config: Config, tmp_path: Path, exported_model: Path) -> Config:  # noqa: F811
    """A config whose data, logs and reports all live under a temporary directory."""
    processed = tmp_path / "processed"
    processed.mkdir()
    for split, rows in (("train", 600), ("val", 200), ("test", 200)):
        make_adult_frame(n_rows=rows, seed=hash(split) % 1000).to_parquet(
            processed / f"{split}.parquet", index=False
        )

    return default_config.model_copy(
        update={
            "paths": default_config.paths.model_copy(
                update={
                    "processed_dir": processed,
                    "logs_dir": tmp_path / "logs",
                    "reports_dir": tmp_path / "reports",
                }
            ),
            "serving": default_config.serving.model_copy(
                update={"model_path": exported_model, "max_batch_size": 50}
            ),
            "monitoring": default_config.monitoring.model_copy(
                update={"drift_sample_size": 120, "psi_bins": 5}
            ),
        }
    )


@pytest.fixture
def api(monitoring_config: Config, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """The real service, with its prediction log pointed at the config's logs directory."""
    monkeypatch.setenv("MODEL_PATH", str(monitoring_config.serving.model_path))

    from income_mlops.serving.app import app

    log_dir = Path(monitoring_config.paths.logs_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    with TestClient(app) as client:
        app.state.prediction_log = log_dir / monitoring_config.serving.prediction_log_filename
        yield client


@pytest.fixture
def routed_httpx(api: TestClient, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Make `simulate_traffic`'s client talk to the TestClient instead of the network.

    The TestClient already ran the app's lifespan, so it cannot be re-entered as a context
    manager; this shim forwards the two calls the module makes and leaves it open.
    """

    class _Shim:
        def __enter__(self) -> _Shim:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def get(self, url: str, **kwargs: Any) -> Any:
            return api.get(url, **kwargs)

        def post(self, url: str, **kwargs: Any) -> Any:
            return api.post(url, **kwargs)

    monkeypatch.setattr(
        "income_mlops.monitoring.simulate_traffic.httpx.Client",
        lambda **_: _Shim(),
    )
    return api
