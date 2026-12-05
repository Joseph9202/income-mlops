# Problem statement

## Business objective

A financial institution sells a **premium product** through outbound sales calls. The sales team
has limited capacity, so it needs to prioritise which customers to contact. Customers with a
high income are substantially more likely to convert, but income is not recorded in the CRM.

The task is therefore to **estimate, from census-style customer attributes, the probability that
a person's annual income exceeds 50 000 USD**, and to rank customers by that probability so the
team works the most promising leads first.

The deliverable is not only a model but a reproducible pipeline: data contract, training,
evaluation with an automatic quality gate, a documented HTTP API, and drift monitoring.

## Machine learning framing

- **Task:** binary classification.
- **Unit of analysis:** one person.
- **Target:** `income` — `1` if annual income `>50K` USD, `0` if `<=50K`.
- **Data:** OpenML [`adult`](https://www.openml.org/d/1590), version 2 — 48 842 rows,
  14 features, fetched programmatically with `sklearn.datasets.fetch_openml`.
- **Class balance:** 23.9 % positives (11 687 of 48 842). The negative class is ~3.2× larger.
- **Split:** stratified 70 / 15 / 15 into train / validation / test, seed 42.

## Cost of errors

| | Predicted `>50K` | Predicted `<=50K` |
| --- | --- | --- |
| **Actually `>50K`** | True positive — a sales call that can convert | **False negative — a lost sale** |
| **Actually `<=50K`** | **False positive — one wasted sales call** | True negative — correctly skipped |

The two errors are **not** symmetric:

- A **false positive** costs one sales call: a few minutes of an agent's time, plus a small
  amount of customer goodwill. It is cheap and recoverable.
- A **false negative** means a qualified customer is never contacted. The institution loses the
  entire margin of a product it would have sold, and the error is invisible — nobody finds out
  the lead was good.

So a false negative costs considerably more than a false positive, which argues for a decision
threshold that favours **recall** over precision. The exact ratio depends on commercial figures
the business has not provided, so rather than inventing a cost matrix this project optimises a
threshold-free ranking metric and then selects the threshold explicitly and reproducibly on the
validation set (default strategy: maximum F1, configurable in `configs/config.yaml`).

## Metrics

**Primary: PR-AUC** (average precision).

With 23.9 % positives, the dataset is moderately imbalanced. PR-AUC is the right primary metric
here because:

1. It summarises the precision/recall trade-off across every threshold, which is exactly what a
   **ranking** problem needs — the sales team will work a list ordered by score, not a binary
   label.
2. Unlike ROC-AUC, it is not inflated by the large negative class: ROC-AUC rewards correctly
   ranking the abundant negatives, which the business does not care about.
3. It needs no cost matrix, so it does not depend on commercial figures we do not have.

**Secondary metrics**, all reported on the test set:

| Metric | What it tells us |
| --- | --- |
| ROC-AUC | Overall ranking quality; comparable with published results on this dataset |
| F1 | Balance of precision and recall at the chosen threshold |
| Precision | Share of contacted customers who really earn `>50K` — wasted-call rate |
| Recall | Share of high-income customers the model finds — lost-sale rate |
| Brier score | Calibration: whether the probabilities can be used as expected values |

Brier score matters beyond accuracy: if the institution later wants to compute an expected value
per call, the probabilities must be *calibrated*, not merely well ordered.

**Fairness slices.** Precision, recall and predicted-positive rate are also reported by `sex`,
`race` and age group, together with the maximum gap between groups. These attributes are
deliberately **excluded from the model's features** but retained for this analysis — see
`docs/eda_summary.md` and `docs/decisions.md`.

## Success criterion

The project succeeds if the tuned LightGBM model **beats a logistic-regression baseline on test
PR-AUC by at least `evaluation.pr_auc_margin`** (default 0.01 absolute).

This is enforced automatically: `make evaluate` compares both models on the test set and exits
with a non-zero code if the margin is not met. Only when the gate passes is the model promoted
to the `champion` alias in the MLflow Model Registry.

Two reference points frame the comparison:

- A `DummyClassifier` sets the floor — PR-AUC ≈ 0.24, the positive-class prevalence.
- Logistic regression on the same preprocessing is the honest baseline: if a gradient-boosted
  model with 30 tuning trials cannot beat a linear model, the extra complexity is not justified.

## Non-goals and constraints

- **The test set is used exactly once**, in the final evaluation. Tuning, threshold selection
  and feature decisions all happen on train/validation only.
- This is a **portfolio project**, not a deployable system. The `adult` dataset is a 1994 US
  census extract: it does not represent any current population, and it encodes historical
  biases. See `docs/model_card.md` for intended and out-of-scope uses.
- No external data enrichment, no deep learning: the goal is to demonstrate engineering
  practice, so the modelling stays deliberately standard for tabular data.
