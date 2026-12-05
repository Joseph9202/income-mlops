"""Shared pytest fixtures.

Fixtures here must never download data or require a trained model, so the suite stays fast and
runnable offline (including in CI).

Both configuration fixtures load an explicit file rather than calling ``load_config()`` with no
arguments: tests must assert the same thing whatever ``$INCOME_MLOPS_CONFIG`` happens to be set
to, so `make test CONFIG=...` cannot change their meaning.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from income_mlops.config import Config, load_config

DEFAULT_CONFIG_FILE = Path("configs/config.yaml")
CI_CONFIG_FILE = Path("configs/config.ci.yaml")


@pytest.fixture(scope="session")
def default_config() -> Config:
    """The full project configuration (`configs/config.yaml`)."""
    return load_config(DEFAULT_CONFIG_FILE)


@pytest.fixture(scope="session")
def ci_config() -> Config:
    """The reduced CI configuration (`configs/config.ci.yaml`)."""
    return load_config(CI_CONFIG_FILE)
