"""Typed, validated configuration loaded from YAML.

The whole project reads its paths, seeds and hyperparameters from here, so no value is
hardcoded in the pipeline code. Every model forbids unknown keys and is immutable, which turns
a typo in the YAML file into an explicit startup error instead of a silent default.
"""

from __future__ import annotations

import os
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ENV_CONFIG_PATH = "INCOME_MLOPS_CONFIG"
DEFAULT_CONFIG_PATH = Path("configs/config.yaml")

ThresholdStrategy = Literal["max_f1", "max_precision_recall_balance", "fixed_05"]


class _Base(BaseModel):
    """Base model: immutable and strict about unknown fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(_Base):
    """Filesystem locations for data and generated artifacts."""

    raw_dir: Path
    processed_dir: Path
    artifacts_dir: Path
    reports_dir: Path
    logs_dir: Path


class DataConfig(_Base):
    """Source dataset and optional row sampling for fast runs."""

    openml_name: str
    openml_version: int = Field(ge=1)
    raw_filename: str
    sample_rows: int | None = Field(default=None, ge=1)


class SplitConfig(_Base):
    """Train/validation/test partition sizes."""

    train_size: float = Field(gt=0.0, lt=1.0)
    val_size: float = Field(gt=0.0, lt=1.0)
    test_size: float = Field(gt=0.0, lt=1.0)
    stratify: bool = True

    @model_validator(mode="after")
    def _sizes_must_sum_to_one(self) -> SplitConfig:
        """Reject split sizes that do not add up to 1.0."""
        total = self.train_size + self.val_size + self.test_size
        if abs(total - 1.0) > 1e-9:
            msg = f"split sizes must sum to 1.0, got {total:.4f}"
            raise ValueError(msg)
        return self


class FeaturesConfig(_Base):
    """Feature inventory decided during EDA.

    Attributes:
        sensitive: Columns kept out of the model but used for the fairness analysis.
    """

    target: str
    numeric: tuple[str, ...] = ()
    categorical: tuple[str, ...] = ()
    excluded: tuple[str, ...] = ()
    sensitive: tuple[str, ...] = ()
    min_frequency: float = Field(default=0.01, ge=0.0, lt=0.5)

    @property
    def model_features(self) -> tuple[str, ...]:
        """Columns fed to the model, in a stable order."""
        return self.numeric + self.categorical


class BaselineConfig(_Base):
    """Settings for the dummy and logistic-regression baselines."""

    cv_folds: int = Field(ge=2)
    logistic_max_iter: int = Field(ge=1)
    logistic_c: float = Field(gt=0.0)


class ModelConfig(_Base):
    """Fixed (non-tuned) settings of the main LightGBM model."""

    n_estimators: int = Field(ge=1)
    early_stopping_rounds: int = Field(ge=1)


class TuningConfig(_Base):
    """Optuna search budget."""

    n_trials: int = Field(ge=1)
    cv_folds: int = Field(ge=2)
    pruning: bool = True
    timeout_seconds: int | None = Field(default=None, ge=1)


class EvaluationConfig(_Base):
    """Threshold selection, reporting detail and the quality gate margin."""

    threshold_strategy: ThresholdStrategy = "max_f1"
    pr_auc_margin: float = Field(ge=0.0)
    permutation_repeats: int = Field(default=5, ge=1)
    calibration_bins: int = Field(default=10, ge=2)
    #: Bin edges for the age segments in the fairness report.
    age_bins: tuple[int, ...] = (16, 25, 35, 45, 55, 65, 90)
    #: Segments smaller than this are reported but excluded from the max-gap statistic,
    #: because a handful of rows produces meaningless rates.
    min_segment_size: int = Field(default=50, ge=1)

    @model_validator(mode="after")
    def _age_bins_must_be_increasing(self) -> EvaluationConfig:
        """Reject bin edges that are not strictly increasing."""
        edges = self.age_bins
        if len(edges) < 2 or any(a >= b for a, b in pairwise(edges)):
            msg = f"age_bins must be strictly increasing with at least 2 edges, got {edges}"
            raise ValueError(msg)
        return self


class MlflowConfig(_Base):
    """Tracking backend, experiment names and registry aliases."""

    tracking_uri: str
    baseline_experiment: str
    training_experiment: str
    registered_model_name: str
    challenger_alias: str
    champion_alias: str


class ServingConfig(_Base):
    """Inference API settings."""

    model_path: Path
    max_batch_size: int = Field(ge=1)
    prediction_log_filename: str


class MonitoringConfig(_Base):
    """Traffic simulation and drift thresholds (PSI traffic light)."""

    # Where simulate_traffic sends its requests. It is configuration, not a constant, so the
    # same command can target a local uvicorn or the compose container.
    api_url: str
    drift_sample_size: int = Field(ge=1)
    drift_fraction: float = Field(ge=0.0, le=1.0)
    psi_bins: int = Field(ge=2)
    psi_watch_threshold: float = Field(gt=0.0)
    psi_drift_threshold: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _thresholds_must_be_ordered(self) -> MonitoringConfig:
        """Ensure the watch threshold is below the drift threshold."""
        if self.psi_watch_threshold >= self.psi_drift_threshold:
            msg = (
                f"psi_watch_threshold ({self.psi_watch_threshold}) must be lower than "
                f"psi_drift_threshold ({self.psi_drift_threshold})"
            )
            raise ValueError(msg)
        return self


class Config(_Base):
    """Root configuration object."""

    seed: int
    paths: PathsConfig
    data: DataConfig
    split: SplitConfig
    features: FeaturesConfig
    baseline: BaselineConfig
    model: ModelConfig
    tuning: TuningConfig
    evaluation: EvaluationConfig
    mlflow: MlflowConfig
    serving: ServingConfig
    monitoring: MonitoringConfig

    @property
    def raw_data_path(self) -> Path:
        """Absolute path of the ingested raw parquet file."""
        return resolve_path(self.paths.raw_dir) / self.data.raw_filename

    def processed_path(self, split: str) -> Path:
        """Absolute path of a processed split parquet file.

        Args:
            split: One of ``train``, ``val`` or ``test``.
        """
        return resolve_path(self.paths.processed_dir) / f"{split}.parquet"


@lru_cache(maxsize=1)
def project_root() -> Path:
    """Repository root, derived from this file's location."""
    return Path(__file__).resolve().parents[2]


def resolve_path(path: Path) -> Path:
    """Make a configured path absolute relative to the repository root.

    Args:
        path: Absolute or repository-relative path.

    Returns:
        An absolute path, so commands behave the same from any working directory.
    """
    return path if path.is_absolute() else project_root() / path


def load_config(path: Path | str | None = None) -> Config:
    """Load and validate the YAML configuration.

    Resolution order: the ``path`` argument, then the ``INCOME_MLOPS_CONFIG`` environment
    variable, then ``configs/config.yaml``.

    Args:
        path: Optional explicit configuration file path.

    Returns:
        The validated configuration.

    Raises:
        FileNotFoundError: If the resolved file does not exist.
    """
    candidate = path or os.environ.get(ENV_CONFIG_PATH) or DEFAULT_CONFIG_PATH
    config_path = resolve_path(Path(candidate))
    if not config_path.is_file():
        msg = f"configuration file not found: {config_path}"
        raise FileNotFoundError(msg)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return Config.model_validate(raw)
