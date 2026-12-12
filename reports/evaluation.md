# Evaluation report

*Generated automatically by `income_mlops.models.evaluate` on
2026-12-12 17:26 UTC. Do not edit by hand.*

Model: `income-classifier` version **1**
· Test rows: **7,327** · Seed: 42

## Quality gate: **PASSED** ✅

The candidate must beat the logistic-regression baseline on test PR-AUC
by at least **0.0100**.

| | Value |
| --- | --- |
| LightGBM PR-AUC | **0.8379** |
| Logistic regression PR-AUC | 0.7694 |
| Improvement | **+0.0686** |
| Required margin | 0.0100 |
| Outcome | **PASSED** ✅ |

Version 1 was promoted to the `champion` alias.

## Decision threshold

Chosen on the **validation** split with the `max_f1` strategy, then frozen
before test was read. The test set contributed to no decision in this project.

| | Value |
| --- | --- |
| Threshold | **0.3510** |
| Validation F1 | 0.7392 |
| Validation precision | 0.6915 |
| Validation recall | 0.7941 |

The baseline gets its own threshold (0.2951), selected the
same way, so the comparison is not biased by a cut-off tuned for one model only.

## Test results

| Metric | LightGBM | Logistic regression | Difference |
| --- | --- | --- | --- |
| PR-AUC | 0.8379 | 0.7694 | +0.0686 ✅ |
| ROC-AUC | 0.9316 | 0.9058 | +0.0257 ✅ |
| F1 | 0.7343 | 0.6880 | +0.0464 ✅ |
| Precision | 0.6952 | 0.6113 | +0.0840 ✅ |
| Recall | 0.7781 | 0.7867 | -0.0086 ❌ |
| Brier | 0.0856 | 0.1015 | -0.0159 ✅ |

Recall is the metric the business cares about most: a false negative is a lost sale, while a
false positive costs one sales call.

### Confusion matrix — LightGBM at threshold 0.3510

| | Predicted `>50K` | Predicted `<=50K` |
| --- | --- | --- |
| **Actually `>50K`** | 1,364 true positives | 389 **false negatives** (lost sales) |
| **Actually `<=50K`** | 598 **false positives** (wasted calls) | 4,976 true negatives |

## Figures

### Precision-recall
![Precision-recall curve](pr_curve.png)

### ROC
![ROC curve](roc_curve.png)

### Calibration
![Calibration curve](calibration_curve.png)

A well-calibrated model lets the sales team read a score as an expected value, not merely a
ranking. The Brier score (0.0856) is the single-number version of this plot.

### Permutation importance
![Permutation importance](permutation_importance.png)

Measured on the input columns rather than the one-hot encoded ones, so each bar names a feature
a business reader recognises.

## Fairness across groups

`sex` and `race` are **not** model inputs (see `docs/eda_summary.md`). They are retained to
measure the outcome per group, because `relationship` is a near-perfect proxy for `sex`
(`Husband` 100 % male, `Wife` 99.9 % female) — excluding a column does not remove its
information, so the only honest statement is a measured one.

#### `sex`

| Group | n | Actual >50K rate | Precision | Recall | Predicted >50K rate |
| --- | --- | --- | --- | --- | --- |
| Female | 2455 | 0.1092 | 0.6903 | 0.6903 | 0.1092 |
| Male | 4872 | 0.3048 | 0.6960 | 0.7939 | 0.3477 |

#### `race`

| Group | n | Actual >50K rate | Precision | Recall | Predicted >50K rate |
| --- | --- | --- | --- | --- | --- |
| Amer-Indian-Eskimo | 71 | 0.1690 | 0.6000 | 0.7500 | 0.2113 |
| Asian-Pac-Islander | 244 | 0.2746 | 0.6494 | 0.7463 | 0.3156 |
| Black | 713 | 0.1374 | 0.7528 | 0.6837 | 0.1248 |
| Other | 68 | 0.1324 | 0.8750 | 0.7778 | 0.1176 |
| White | 6231 | 0.2515 | 0.6943 | 0.7856 | 0.2845 |

#### `age_group`

| Group | n | Actual >50K rate | Precision | Recall | Predicted >50K rate |
| --- | --- | --- | --- | --- | --- |
| (16, 25] | 1465 | 0.0130 | 0.7143 | 0.5263 | 0.0096 |
| (25, 35] | 1993 | 0.2007 | 0.6640 | 0.6275 | 0.1897 |
| (35, 45] | 1792 | 0.3410 | 0.6959 | 0.8429 | 0.4129 |
| (45, 55] | 1187 | 0.4010 | 0.7051 | 0.8487 | 0.4827 |
| (55, 65] | 621 | 0.3092 | 0.7039 | 0.7552 | 0.3317 |
| (65, 90] | 269 | 0.2045 | 0.7647 | 0.7091 | 0.1896 |

#### Maximum gap between groups

Groups with fewer than 50 test rows are shown above but excluded here, because a rate computed on a handful of rows is noise.

| Attribute | Precision gap | Recall gap | Predicted-rate gap | Groups compared |
| --- | --- | --- | --- | --- |
| age_group | 0.1007 | 0.3224 | 0.4732 | 6 |
| race | 0.2750 | 0.1019 | 0.1979 | 5 |
| sex | 0.0057 | 0.1036 | 0.2385 | 2 |

## Reproducing this report

```bash
make data      # download, validate and split, seed 42
make train     # tune and register the challenger
make evaluate  # this report, and the quality gate
```
