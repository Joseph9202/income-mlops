"""Checks on the compose stack that the Python test suite can make without Docker.

These guard one defect found when the image was first run: the api container could not append
to the bind-mounted ``logs/`` directory, because a bind mount keeps the host's ownership while
the image's own uid is 10001. Prediction logs are the drift report's only input, so losing them
silently would break monitoring without failing a single request.
"""

from typing import Any

import pytest
import yaml

from income_mlops.config import project_root

COMPOSE_FILE = project_root() / "docker-compose.yml"


@pytest.fixture(scope="module")
def compose() -> dict[str, Any]:
    """Parse docker-compose.yml."""
    content: dict[str, Any] = yaml.safe_load(COMPOSE_FILE.read_text(encoding="utf-8"))
    return content


@pytest.fixture(scope="module")
def api_service(compose: dict[str, Any]) -> dict[str, Any]:
    """Return the api service definition."""
    service: dict[str, Any] = compose["services"]["api"]
    return service


def test_api_runs_as_the_host_user(api_service: dict[str, Any]) -> None:
    """The api container must run as the host uid so it can write the prediction log."""
    assert "DOCKER_UID" in api_service["user"]
    assert "DOCKER_GID" in api_service["user"]


def test_api_user_falls_back_to_the_image_uid(api_service: dict[str, Any]) -> None:
    """Without the variables the container still runs non-root, on the image's own uid."""
    assert "10001" in api_service["user"]


def test_logs_are_bind_mounted(api_service: dict[str, Any]) -> None:
    """Predictions must land on the host, where the drift report reads them."""
    assert "./logs:/app/logs" in api_service["volumes"]


def test_makefile_exports_the_host_user() -> None:
    """compose only receives the host uid because the Makefile exports it."""
    makefile = (project_root() / "Makefile").read_text(encoding="utf-8")
    assert "export DOCKER_UID := $(shell id -u)" in makefile
    assert "export DOCKER_GID := $(shell id -g)" in makefile


def test_dockerfile_copies_the_readme() -> None:
    """pyproject.toml declares README.md as the package readme, so the wheel build needs it."""
    dockerfile = (project_root() / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY README.md" in dockerfile


def test_readme_is_not_excluded_from_the_build_context() -> None:
    """A .dockerignore entry for it would break the build the previous test guards."""
    patterns = {
        line.strip()
        for line in (project_root() / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    assert not patterns & {"README.md", "*.md", "/README.md"}


def test_mlflow_service_exists(compose: dict[str, Any]) -> None:
    """The tracking UI ships from the same file, as a second target."""
    assert compose["services"]["mlflow"]["build"]["target"] == "mlflow"


def test_api_and_mlflow_build_from_different_targets(compose: dict[str, Any]) -> None:
    """The split is the whole point: the api image must not install the training extra."""
    api_target = compose["services"]["api"]["build"]["target"]
    mlflow_target = compose["services"]["mlflow"]["build"]["target"]
    assert api_target != mlflow_target
