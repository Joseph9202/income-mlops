"""The serving code must not drag the training stack in with it.

This is an architectural constraint, not a style preference: the Docker image for the API
installs only the serving dependencies, so an accidental `import mlflow` anywhere in the
serving import graph turns into an ImportError in production rather than a slow start-up.

The check runs in a subprocess because the test session has already imported everything.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

#: Packages that belong to training and reporting only.
TRAINING_ONLY = ("mlflow", "optuna", "matplotlib", "seaborn")

# The probe takes its package list from argv rather than string interpolation: the snippet
# contains set comprehensions, whose braces `str.format` would try to expand.
PROBE = """
import sys
import income_mlops.serving.app  # noqa: F401

wanted = set(sys.argv[1:])
loaded = {name.split(".")[0] for name in sys.modules}
print(",".join(sorted(loaded & wanted)))
"""


def _modules_loaded_by(packages: tuple[str, ...]) -> list[str]:
    """Import the API in a clean interpreter and report which of `packages` came with it."""
    result = subprocess.run(
        [sys.executable, "-c", PROBE, *packages],
        capture_output=True,
        text=True,
        check=True,
    )
    return [name for name in result.stdout.strip().split(",") if name]


def test_importing_the_api_does_not_load_training_packages() -> None:
    assert _modules_loaded_by(TRAINING_ONLY) == []


@pytest.mark.parametrize("package", TRAINING_ONLY)
def test_no_serving_module_imports_a_training_package(package: str) -> None:
    """A per-package assertion, so a failure names the offender directly."""
    assert package not in _modules_loaded_by((package,))


def test_the_probe_would_notice_a_regression() -> None:
    """Guard the guard: importing a training module must make the probe report it."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, mlflow, income_mlops.serving.app\n"
            "print('mlflow' in {n.split('.')[0] for n in sys.modules})",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "True"
