"""Evaluation figures for `reports/`.

They share `income_mlops.plotting`, so the report and the EDA notebook read as one document and
every series colour clears the colour-vision-deficiency separation threshold.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from income_mlops.config import Config, resolve_path
from income_mlops.logging_setup import get_logger
from income_mlops.plotting import (
    BASELINE,
    INK_MUTED,
    SERIES,
    annotate_bars,
    apply_style,
)

# Headless backend: the report is generated in CI and inside Docker, where no display exists.
# Set after the imports (and before any figure is created) so the import block stays ordered.
matplotlib.use("Agg")

logger = get_logger(__name__)

CANDIDATE_LABEL = "LightGBM"
BASELINE_LABEL = "Logistic regression"


def _save(figure: Figure, directory: Path, name: str) -> Path:
    """Write a figure to the reports directory and close it."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    figure.savefig(path)
    plt.close(figure)
    logger.info("Wrote %s", path)
    return path


def plot_precision_recall(
    y_true: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray,
    directory: Path,
) -> Path:
    """Precision-recall curves for both models, with the no-skill floor.

    Args:
        y_true: Test labels.
        candidate: Candidate probabilities.
        baseline: Baseline probabilities.
        directory: Output directory.

    Returns:
        The written path.
    """
    figure, ax = plt.subplots(figsize=(6, 4.2))
    for probabilities, label, colour in (
        (candidate, CANDIDATE_LABEL, SERIES[0]),
        (baseline, BASELINE_LABEL, SERIES[1]),
    ):
        precision, recall, _ = precision_recall_curve(y_true, probabilities)
        score = average_precision_score(y_true, probabilities)
        ax.plot(recall, precision, color=colour, label=f"{label} (PR-AUC {score:.3f})")

    prevalence = float(np.mean(y_true))
    ax.axhline(
        prevalence,
        color=INK_MUTED,
        linestyle="--",
        linewidth=1.2,
        label=f"No skill ({prevalence:.3f})",
    )
    ax.set_title("Precision-recall on the test split")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right")
    figure.tight_layout()
    return _save(figure, directory, "pr_curve")


def plot_roc(
    y_true: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray,
    directory: Path,
) -> Path:
    """ROC curves for both models.

    Args:
        y_true: Test labels.
        candidate: Candidate probabilities.
        baseline: Baseline probabilities.
        directory: Output directory.

    Returns:
        The written path.
    """
    figure, ax = plt.subplots(figsize=(6, 4.2))
    for probabilities, label, colour in (
        (candidate, CANDIDATE_LABEL, SERIES[0]),
        (baseline, BASELINE_LABEL, SERIES[1]),
    ):
        false_positive, true_positive, _ = roc_curve(y_true, probabilities)
        score = roc_auc_score(y_true, probabilities)
        ax.plot(false_positive, true_positive, color=colour, label=f"{label} (ROC-AUC {score:.3f})")

    ax.plot([0, 1], [0, 1], color=INK_MUTED, linestyle="--", linewidth=1.2, label="Chance")
    ax.set_title("ROC on the test split")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    figure.tight_layout()
    return _save(figure, directory, "roc_curve")


def plot_calibration(
    y_true: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray,
    directory: Path,
    bins: int,
) -> Path:
    """Reliability diagram: are the probabilities usable as expected values?

    Args:
        y_true: Test labels.
        candidate: Candidate probabilities.
        baseline: Baseline probabilities.
        directory: Output directory.
        bins: Number of calibration bins.

    Returns:
        The written path.
    """
    figure, ax = plt.subplots(figsize=(6, 4.4))
    ax.plot([0, 1], [0, 1], color=INK_MUTED, linestyle="--", linewidth=1.2, label="Perfect")
    for probabilities, label, colour in (
        (candidate, CANDIDATE_LABEL, SERIES[0]),
        (baseline, BASELINE_LABEL, SERIES[1]),
    ):
        observed, predicted = calibration_curve(y_true, probabilities, n_bins=bins)
        ax.plot(predicted, observed, marker="o", color=colour, label=label)

    ax.set_title("Calibration on the test split")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    figure.tight_layout()
    return _save(figure, directory, "calibration_curve")


def plot_permutation_importance(
    pipeline: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
    directory: Path,
    repeats: int,
    seed: int,
) -> Path:
    """Permutation importance of the input columns, measured in PR-AUC lost.

    Importance is computed on the *input* columns rather than the one-hot encoded ones, so each
    bar is a feature a business reader recognises.

    Args:
        pipeline: The fitted candidate pipeline.
        features: Test inputs.
        target: Test labels.
        directory: Output directory.
        repeats: Permutation repeats per feature.
        seed: Random seed.

    Returns:
        The written path.
    """
    result = permutation_importance(
        pipeline,
        features,
        target,
        scoring="average_precision",
        n_repeats=repeats,
        random_state=seed,
        n_jobs=-1,
    )
    order = np.argsort(result.importances_mean)
    names = [features.columns[i] for i in order]
    means = result.importances_mean[order]
    errors = result.importances_std[order]

    figure, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(names, means, xerr=errors, color=SERIES[0], height=0.65, ecolor=BASELINE, capsize=3)
    annotate_bars(ax, fmt="{:.3f}", horizontal=True)
    ax.set_title(f"Permutation importance ({repeats} repeats, PR-AUC drop)")
    ax.set_xlabel("Mean decrease in PR-AUC when the column is shuffled")
    ax.set_xlim(left=0, right=float(max(means + errors)) * 1.25)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    figure.tight_layout()
    return _save(figure, directory, "permutation_importance")


def build_all_figures(
    *,
    config: Config,
    y_true: np.ndarray,
    candidate_probabilities: np.ndarray,
    baseline_probabilities: np.ndarray,
    pipeline: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
) -> dict[str, Path]:
    """Generate every evaluation figure.

    Args:
        config: Validated project configuration.
        y_true: Test labels.
        candidate_probabilities: Candidate probabilities on test.
        baseline_probabilities: Baseline probabilities on test.
        pipeline: The fitted candidate pipeline, for permutation importance.
        features: Test inputs.
        target: Test labels as a Series.

    Returns:
        A mapping of figure name to written path.
    """
    apply_style()
    directory = resolve_path(config.paths.reports_dir)
    return {
        "pr_curve": plot_precision_recall(
            y_true, candidate_probabilities, baseline_probabilities, directory
        ),
        "roc_curve": plot_roc(y_true, candidate_probabilities, baseline_probabilities, directory),
        "calibration_curve": plot_calibration(
            y_true,
            candidate_probabilities,
            baseline_probabilities,
            directory,
            config.evaluation.calibration_bins,
        ),
        "permutation_importance": plot_permutation_importance(
            pipeline,
            features,
            target,
            directory,
            config.evaluation.permutation_repeats,
            config.seed,
        ),
    }
