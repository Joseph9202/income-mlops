"""Tests for the CLI entry points the Makefile invokes.

`make data`, `make baseline`, `make train`, `make evaluate` and `make export` all call a
module's `main()`. These are the thinnest functions in the project and the easiest to break
with a rename, so they get their own tests: the heavy work is patched out and only the wiring
— load the config, call the right function, exit with the right status — is checked.
"""

from __future__ import annotations

from typing import Any

import pytest

from income_mlops.config import Config, load_config


@pytest.fixture(autouse=True)
def _default_config_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Entry points read the config from the environment, like `make` does."""
    monkeypatch.setenv("INCOME_MLOPS_CONFIG", "configs/config.yaml")


def test_ingest_main_runs_ingest_with_the_loaded_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from income_mlops.data import ingest as module

    seen: dict[str, Any] = {}

    def fake_ingest(config: Config) -> Any:
        seen["config"] = config
        return make_frame()

    def make_frame() -> Any:
        import pandas as pd

        return pd.DataFrame({"a": [1, 2, 3]})

    monkeypatch.setattr(module, "ingest", fake_ingest)
    module.main()
    assert seen["config"].seed == load_config().seed


def test_split_main_runs_the_split(monkeypatch: pytest.MonkeyPatch) -> None:
    from income_mlops.data import split as module

    called: dict[str, Any] = {}

    def fake_run_split(config: Config) -> dict[str, Any]:
        called["config"] = config
        return {}

    monkeypatch.setattr(module, "run_split", fake_run_split)
    module.main()
    assert called["config"].seed == 42


def test_baseline_main_reports_the_best_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from income_mlops.models import baseline as module

    results = {
        "dummy": {"pr_auc_mean": 0.24, "pr_auc_std": 0.0, "roc_auc_mean": 0.5, "f1_mean": 0.0},
        "logistic_regression": {
            "pr_auc_mean": 0.76,
            "pr_auc_std": 0.01,
            "roc_auc_mean": 0.90,
            "f1_mean": 0.65,
        },
    }
    monkeypatch.setattr(module, "run_baselines", lambda config: results)
    module.main()  # must pick the best without raising


def test_train_main_runs_training(monkeypatch: pytest.MonkeyPatch) -> None:
    from income_mlops.models import train as module

    called: dict[str, Any] = {}
    monkeypatch.setattr(module, "train", lambda config: called.setdefault("config", config) or {})
    module.main()
    assert called["config"].tuning.n_trials == load_config().tuning.n_trials


def test_export_main_runs_the_export(monkeypatch: pytest.MonkeyPatch) -> None:
    from income_mlops.models import export as module

    called: dict[str, Any] = {}

    def fake_export(config: Config) -> Any:
        called["config"] = config
        return config.serving.model_path

    monkeypatch.setattr(module, "export_champion", fake_export)
    module.main()
    assert "config" in called


def test_evaluate_main_succeeds_when_the_gate_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    from income_mlops.models import evaluate as module

    monkeypatch.setattr(
        module,
        "run_evaluation",
        lambda config: {"quality_gate_passed": True, "model_version": "1"},
    )
    module.main()  # must not raise


def test_evaluate_main_exits_non_zero_when_the_gate_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This is what stops `make all` and CI when the model regresses."""
    from income_mlops.models import evaluate as module

    monkeypatch.setattr(
        module,
        "run_evaluation",
        lambda config: {"quality_gate_passed": False, "model_version": "1"},
    )
    with pytest.raises(SystemExit) as exit_info:
        module.main()
    assert exit_info.value.code == 1
