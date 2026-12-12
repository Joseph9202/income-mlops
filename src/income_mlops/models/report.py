"""Generate `reports/evaluation.md` from the evaluation results.

The report is written by code, not by hand, so it can never disagree with the numbers the
quality gate acted on.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from income_mlops.config import Config, resolve_path
from income_mlops.logging_setup import get_logger
from income_mlops.models.metrics import PRIMARY_METRIC

logger = get_logger(__name__)

REPORT_FILENAME = "evaluation.md"

#: Metrics shown in the headline comparison table, in reading order.
HEADLINE_METRICS = ("pr_auc", "roc_auc", "f1", "precision", "recall", "brier")

METRIC_LABELS = {
    "pr_auc": "PR-AUC",
    "roc_auc": "ROC-AUC",
    "f1": "F1",
    "precision": "Precision",
    "recall": "Recall",
    "brier": "Brier",
}


def _table(frame: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    """Render a DataFrame as a GitHub-flavoured markdown table."""
    formatted = frame.copy()
    for column in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[column]):
            formatted[column] = formatted[column].map(floatfmt.format)
    header = "| " + " | ".join(str(c) for c in formatted.columns) + " |"
    divider = "| " + " | ".join("---" for _ in formatted.columns) + " |"
    rows = [
        "| " + " | ".join(str(value) for value in record) + " |"
        for record in formatted.itertuples(index=False)
    ]
    return "\n".join([header, divider, *rows])


def _comparison_table(summary: dict[str, Any]) -> str:
    """Candidate against baseline on every headline metric."""
    candidate = summary["candidate"]["metrics"]
    baseline = summary["baseline"]["metrics"]
    rows = []
    for metric in HEADLINE_METRICS:
        delta = candidate[metric] - baseline[metric]
        # Brier is an error: lower is better, so the arrow points the other way.
        better = delta < 0 if metric == "brier" else delta > 0
        rows.append(
            {
                "Metric": METRIC_LABELS[metric],
                "LightGBM": candidate[metric],
                "Logistic regression": baseline[metric],
                "Difference": f"{delta:+.4f} {'✅' if better else '❌'}",
            }
        )
    return _table(pd.DataFrame(rows))


def _confusion_table(evaluation: dict[str, Any]) -> str:
    """Confusion matrix with the business meaning of each cell."""
    counts = evaluation["confusion"]
    return "\n".join(
        [
            "| | Predicted `>50K` | Predicted `<=50K` |",
            "| --- | --- | --- |",
            f"| **Actually `>50K`** | {counts['true_positives']:,} true positives "
            f"| {counts['false_negatives']:,} **false negatives** (lost sales) |",
            f"| **Actually `<=50K`** | {counts['false_positives']:,} **false positives** "
            f"(wasted calls) | {counts['true_negatives']:,} true negatives |",
        ]
    )


def _segment_section(segments: pd.DataFrame, gaps: pd.DataFrame, config: Config) -> str:
    """Per-group metrics plus the maximum gap between groups."""
    parts: list[str] = []
    display = segments.rename(
        columns={
            "group": "Group",
            "n": "n",
            "actual_positive_rate": "Actual >50K rate",
            "precision": "Precision",
            "recall": "Recall",
            "predicted_positive_rate": "Predicted >50K rate",
        }
    )
    for attribute in segments["attribute"].unique():
        subset = display[display["attribute"] == attribute].drop(columns=["attribute"])
        parts.append(f"#### `{attribute}`\n\n{_table(subset)}")

    gap_display = gaps.rename(
        columns={
            "attribute": "Attribute",
            "precision": "Precision gap",
            "recall": "Recall gap",
            "predicted_positive_rate": "Predicted-rate gap",
            "groups_compared": "Groups compared",
        }
    )
    parts.append(
        "#### Maximum gap between groups\n\n"
        f"Groups with fewer than {config.evaluation.min_segment_size} test rows are shown above "
        "but excluded here, because a rate computed on a handful of rows is noise.\n\n"
        f"{_table(gap_display)}"
    )
    return "\n\n".join(parts)


def build_report(
    config: Config,
    summary: dict[str, Any],
    segments: pd.DataFrame,
    gaps: pd.DataFrame,
    figures: dict[str, Path],
) -> str:
    """Assemble the markdown report.

    Args:
        config: Validated project configuration.
        summary: The evaluation summary.
        segments: Per-group metrics.
        gaps: Maximum gap per sensitive attribute.
        figures: Mapping of figure name to path.

    Returns:
        The report as a markdown string.
    """
    threshold = summary["threshold"]
    candidate = summary["candidate"]["metrics"]
    baseline = summary["baseline"]["metrics"]
    improvement = candidate[PRIMARY_METRIC] - baseline[PRIMARY_METRIC]
    passed = summary["quality_gate_passed"]
    verdict = "**PASSED** ✅" if passed else "**FAILED** ❌"
    relative = {name: path.name for name, path in figures.items()}

    return f"""# Evaluation report

*Generated automatically by `income_mlops.models.evaluate` on
{datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")}. Do not edit by hand.*

Model: `{config.mlflow.registered_model_name}` version **{summary["model_version"]}**
· Test rows: **{summary["test_rows"]:,}** · Seed: {config.seed}

## Quality gate: {verdict}

The candidate must beat the logistic-regression baseline on test {METRIC_LABELS[PRIMARY_METRIC]}
by at least **{summary["pr_auc_margin"]:.4f}**.

| | Value |
| --- | --- |
| LightGBM {METRIC_LABELS[PRIMARY_METRIC]} | **{candidate[PRIMARY_METRIC]:.4f}** |
| Logistic regression {METRIC_LABELS[PRIMARY_METRIC]} | {baseline[PRIMARY_METRIC]:.4f} |
| Improvement | **{improvement:+.4f}** |
| Required margin | {summary["pr_auc_margin"]:.4f} |
| Outcome | {verdict} |

{
        f"Version {summary['model_version']} was promoted to the `{summary['promoted_to']}` alias."
        if passed
        else "Nothing was promoted; the pipeline exits with a non-zero status."
    }

## Decision threshold

Chosen on the **validation** split with the `{threshold["strategy"]}` strategy, then frozen
before test was read. The test set contributed to no decision in this project.

| | Value |
| --- | --- |
| Threshold | **{threshold["value"]:.4f}** |
| Validation F1 | {threshold["val_f1"]:.4f} |
| Validation precision | {threshold["val_precision"]:.4f} |
| Validation recall | {threshold["val_recall"]:.4f} |

The baseline gets its own threshold ({summary["baseline_threshold"]["value"]:.4f}), selected the
same way, so the comparison is not biased by a cut-off tuned for one model only.

## Test results

{_comparison_table(summary)}

Recall is the metric the business cares about most: a false negative is a lost sale, while a
false positive costs one sales call.

### Confusion matrix — LightGBM at threshold {threshold["value"]:.4f}

{_confusion_table(summary["candidate"])}

## Figures

### Precision-recall
![Precision-recall curve]({relative["pr_curve"]})

### ROC
![ROC curve]({relative["roc_curve"]})

### Calibration
![Calibration curve]({relative["calibration_curve"]})

A well-calibrated model lets the sales team read a score as an expected value, not merely a
ranking. The Brier score ({candidate["brier"]:.4f}) is the single-number version of this plot.

### Permutation importance
![Permutation importance]({relative["permutation_importance"]})

Measured on the input columns rather than the one-hot encoded ones, so each bar names a feature
a business reader recognises.

## Fairness across groups

`sex` and `race` are **not** model inputs (see `docs/eda_summary.md`). They are retained to
measure the outcome per group, because `relationship` is a near-perfect proxy for `sex`
(`Husband` 100 % male, `Wife` 99.9 % female) — excluding a column does not remove its
information, so the only honest statement is a measured one.

{_segment_section(segments, gaps, config)}

## Reproducing this report

```bash
make data      # download, validate and split, seed {config.seed}
make train     # tune and register the challenger
make evaluate  # this report, and the quality gate
```
"""


def write_evaluation_report(
    config: Config,
    summary: dict[str, Any],
    segments: pd.DataFrame,
    gaps: pd.DataFrame,
    figures: dict[str, Path],
) -> Path:
    """Write the markdown report to the reports directory.

    Args:
        config: Validated project configuration.
        summary: The evaluation summary.
        segments: Per-group metrics.
        gaps: Maximum gap per sensitive attribute.
        figures: Mapping of figure name to path.

    Returns:
        The written path.
    """
    directory = resolve_path(config.paths.reports_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / REPORT_FILENAME
    path.write_text(build_report(config, summary, segments, gaps, figures), encoding="utf-8")
    logger.info("Wrote %s", path)
    return path
