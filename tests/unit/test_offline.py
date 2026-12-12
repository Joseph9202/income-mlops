"""Guard: the test suite must run without network access.

CI should not depend on OpenML being reachable, and a developer on a plane should be able to
run `make test`. This installs a socket that refuses outbound connections and then exercises
the data, feature and serving paths that could plausibly reach out.
"""

from __future__ import annotations

import socket
from collections.abc import Iterator
from typing import Any

import pytest

from income_mlops.config import Config
from income_mlops.data.schema import validate_frame
from income_mlops.features.build import build_preprocessor, split_features_target
from income_mlops.models.baseline import build_logistic_pipeline
from tests.data.conftest import make_adult_frame


class NetworkAccessError(RuntimeError):
    """Raised when test code attempts an outbound connection."""


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Make any attempt to open a socket fail loudly."""

    def blocked(*args: Any, **kwargs: Any) -> None:
        msg = "test code attempted a network connection"
        raise NetworkAccessError(msg)

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    yield


def test_the_guard_actually_blocks_connections(no_network: None) -> None:
    """Without this, the tests below would pass even if the guard did nothing."""
    with pytest.raises(NetworkAccessError):
        socket.create_connection(("example.com", 80))


def test_synthetic_fixtures_need_no_network(no_network: None) -> None:
    frame = make_adult_frame(n_rows=100)
    assert len(validate_frame(frame, name="offline")) == 100


def test_training_a_baseline_needs_no_network(no_network: None, default_config: Config) -> None:
    features, target = split_features_target(make_adult_frame(n_rows=200), default_config)
    pipeline = build_logistic_pipeline(default_config).fit(features, target)
    probabilities = pipeline.predict_proba(features)[:, 1]
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_the_preprocessor_needs_no_network(no_network: None, default_config: Config) -> None:
    frame = make_adult_frame(n_rows=100)
    assert build_preprocessor(default_config).fit_transform(frame).shape[0] == 100
