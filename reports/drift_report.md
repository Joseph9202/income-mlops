# Drift report

Generated 2026-12-14T04:22:29+00:00.

No feature crossed the drift threshold; 1 on watch. The largest index is `hours_per_week` at **0.1311**
(🟡 watch).

| | |
| --- | --- |
| Predictions analysed | 2000 |
| Window | 2026-12-14T04:22:26.611+00:00 to 2026-12-14T04:22:26.669+00:00 |
| Model version(s) | 1 |
| Reference (features) | `train` split, adult v2 |
| Reference (probabilities) | `val` split, scored with the exported model |
| Thresholds | watch ≥ 0.1, drift ≥ 0.25 |

## Traffic light

| Feature | Kind | Bins | PSI | Status |
| --- | --- | ---: | ---: | --- |
| `hours_per_week` | numeric | 9 | 0.1311 | 🟡 watch |
| `age` | numeric | 10 | 0.0735 | 🟢 stable |
| `native_country` | categorical | 42 | 0.0321 | 🟢 stable |
| `capital_loss` | numeric | 10 | 0.0092 | 🟢 stable |
| `occupation` | categorical | 15 | 0.0086 | 🟢 stable |
| `workclass` | categorical | 9 | 0.0035 | 🟢 stable |
| `education_num` | numeric | 9 | 0.0031 | 🟢 stable |
| `capital_gain` | numeric | 9 | 0.0016 | 🟢 stable |
| `relationship` | categorical | 6 | 0.0015 | 🟢 stable |
| `marital_status` | categorical | 7 | 0.0010 | 🟢 stable |

## Model output

The score distribution is reported separately: inputs can look stable while the model's own
output moves, and the opposite is just as possible.

| Feature | Kind | Bins | PSI | Status |
| --- | --- | ---: | ---: | --- |
| `predicted_probability` | output | 10 | 0.0125 | 🟢 stable |

## How the bins were chosen

Decile binning is unusable on this dataset. Four of the five numeric features produce duplicate
decile edges on `train`, and `capital_gain` — the model's most important feature by permutation
importance — collapses to a single bin, whose share is 100 % in every period by construction.
Its index would be exactly 0 however far the feature drifted.

So any value holding at least `1 / 10` of the reference is given a bin
of its own, and the remaining values are split by quantiles across the bins that are left. That
leaves `capital_gain` with one bin for its 91.9 % zeros and the rest covering the non-zero tail,
which makes a change in how often gains are reported visible. Missing values are their own
category rather than being dropped, because Phase 2 found missingness itself to be informative.

## Reading this report

PSI answers "has the population moved", not "has the model got worse". A drifted feature is a
prompt to check whether the relationship it had with the target still holds — on labelled data,
once labels arrive. Nothing here observes an outcome, so none of it measures accuracy.

**The index has a noise floor that depends on the sample size, and it is not negligible.**
Resampling undrifted records 20 times at each size gives, against `train`:

| Records | `native_country` noise (p50 / p95) | injected shift in `hours_per_week` |
| ---: | ---: | ---: |
| 500 | 0.177 / 0.233 | 0.177 |
| 2 000 | 0.036 / 0.047 | 0.152 |

At 500 records the 41 categories of `native_country` alone produce a median index of 0.177 with
**no drift injected at all** — above the watch threshold and nearly at the drift threshold, so
the monitor would raise a false alarm every run. `monitoring.drift_sample_size` is therefore
2000, not 500. A high-cardinality feature reported near the
threshold on a small sample is far more likely to be sampling noise than a population change.

The converse also holds: **a feature can sit far above its own noise floor and still read
"stable"**. Shifting 30 % of records by +15 years moves `age` to roughly 0.07 — fifteen times
its 0.005 noise floor at this sample size, yet below the 0.1 watch line. The 0.1 / 0.25 pair is
industry convention from credit scoring, not a property of this dataset, so a feature's index is
worth reading against its noise floor as well as against the fixed thresholds.
