# Model card — `income-classifier` v1

Following the structure of *Model Cards for Model Reporting* (Mitchell et al., 2019). Every
number here is reproduced by `make all` at seed 42; the test figures come from
[`reports/evaluation.json`](../reports/evaluation.json), written by `make evaluate`.

---

## Model details

| | |
| --- | --- |
| **Name / version** | `income-classifier`, version 1, MLflow alias `champion` |
| **Date** | 2026-12-12 |
| **Type** | Gradient-boosted decision trees (LightGBM 4.7) inside a scikit-learn `Pipeline` |
| **Output** | A calibrated-ish probability in `[0, 1]`, plus a binary label at threshold **0.3510** |
| **Preprocessing** | Median imputation + standardisation for numerics; most-frequent imputation + one-hot (`min_frequency=0.01`, `handle_unknown="ignore"`) for categoricals. One shared preprocessor for both models, so the comparison is honest — scaling is irrelevant to trees but required by logistic regression |
| **Hyperparameters** | `learning_rate` 0.0293, `num_leaves` 24, `max_depth` 10, 478 of 500 trees (early stopping on validation) — found by Optuna, 30 trials, 5-fold CV on train, 9 pruned |
| **Training data** | 34 188 rows (70 % of OpenML `adult` v2), seed 42 |
| **Licence** | MIT. The `adult` dataset is public US Census Bureau data. |
| **Contact** | Repository issues |

The artifact served in production is `artifacts/model/model.joblib` (1.3 MB) plus
`metadata.json`, which carries the version, the threshold, the test metrics and the SHA-256 of
every data split. The serving container does not install MLflow.

## Intended use

**Primary use.** Ranking a list of prospective customers by the probability that their annual
income exceeds 50 000 USD, so a sales team with limited capacity contacts the most promising
leads first. The ranking is the product; the binary label is a convenience.

**Primary users.** The engineer or analyst operating the pipeline, and a sales-operations team
consuming the ranking.

**Out of scope — do not use this model for:**

- Any **credit, lending, insurance, employment, housing or benefits decision**. The training
  data is a 1994 census extract and the model has no legal, ethical or regulatory validation.
- Any decision about an **individual** rather than the ordering of a list. The model's value is
  in aggregate ranking quality; a single probability carries no individual guarantee.
- **Adverse-action reasoning.** Permutation importance explains the model globally, not any
  particular prediction.
- Populations **outside 1990s US census demographics**. Every category Literal in the API schema
  comes from that extract; a current population differs in income distribution, occupational
  structure and the meaning of 50 000 USD itself.
- Inferring **actual income**. The target is a 1994 binary threshold, not an amount.

## Factors

**Groups reported.** `sex` (2 groups), `race` (5), and age bucketed into six bands. These are
measured and published, not optimised for.

**`sex` and `race` are not model inputs**, and that is not a fairness claim. The EDA found
`relationship` to be a near-perfect proxy for `sex` — `Husband` is 100 % male and `Wife` 99.9 %
female — so removing the column removes the audit trail, not the information. The honest
position is to exclude them from the features (so no decision is *explicitly* conditioned on
them) and to publish the per-group outcome gaps anyway. See
[`docs/decisions.md`](decisions.md#adr-003--exclude-sex-and-race-as-features-but-keep-measuring-them).

**Instrumentation.** `fnlwgt`, the census sampling weight, is excluded: it describes the survey
design, not the person (correlation with the target −0.009).

## Metrics

**Primary: PR-AUC** (average precision), because the problem is a ranking problem with 23.9 %
positives and ROC-AUC is inflated by correctly ordering the abundant negatives.

**Threshold:** 0.3510, selected on the **validation** split by maximising F1 and frozen before
the test set was read. It is below 0.5 because the business loses more on a false negative than
on a false positive.

**Decision rule for shipping:** the candidate must beat logistic regression on **test** PR-AUC
by ≥ 0.01 absolute, or it is not promoted and `make export` fails.

## Evaluation data

The held-out 15 % test split: **7 327 rows**, stratified, prevalence 0.2393 (identical to train
and validation). SHA-256 `ef284be8…` recorded in `data/processed/split_metadata.json`.

**The test set was read exactly once.** Tuning, threshold selection and feature decisions all
used train and validation only. This is a property of the pipeline, not a promise: hyperparameter
search reads `train` (via CV), early stopping and the threshold read `val`, and `test` is loaded
in one module, `models/evaluate.py`.

## Training data

70 % of OpenML `adult` v2 = 34 188 rows. 23.93 % positives. Missing values occur in exactly three
columns — `workclass` (5.8 %), `occupation` (5.8 %), `native_country` (1.7 %) — and version 2
publishes them as `NaN` rather than the raw UCI `"?"`.

Full exploratory analysis and the finding behind each feature decision:
[`docs/eda_summary.md`](eda_summary.md).

## Quantitative analysis

### Overall, on test

| Metric | **LightGBM** | Logistic regression | Dummy (prior) |
| --- | --- | --- | --- |
| **PR-AUC** | **0.8379** | 0.7694 | 0.2393 |
| ROC-AUC | 0.9316 | 0.9058 | 0.5000 |
| F1 | 0.7343 | 0.6880 | 0.0000 |
| Precision | 0.6952 | 0.6113 | — |
| Recall | 0.7781 | 0.7867 | 0.0000 |
| Brier | 0.0856 | 0.1015 | — |

Dummy figures are 5-fold CV on train, where a constant predictor's score is already exact.

At the operating threshold, 7 327 test customers produce 1 364 true positives, **389 false
negatives (lost sales)**, **598 false positives (wasted calls)** and 4 976 true negatives.

Note that LightGBM **loses 0.9 points of recall** to logistic regression while gaining 8.4
points of precision. On the stated cost asymmetry recall matters more, so the gate — which is
decided on PR-AUC, a threshold-free ranking metric — is the right place for the decision: a
better-ranking model can be moved to any recall the business wants by lowering the threshold,
whereas a worse-ranking model cannot.

### By group

Full tables, including groups with fewer than 50 rows, are in
[`reports/evaluation.md`](../reports/evaluation.md).

| Attribute | Precision gap | Recall gap | Predicted-rate gap |
| --- | --- | --- | --- |
| `age_group` | 0.1007 | 0.3224 | **0.4732** |
| `race` | **0.2750** | 0.1019 | 0.1979 |
| `sex` | 0.0057 | 0.1036 | 0.2385 |

Read these in context:

- **`sex`.** Males are predicted `>50K` at 34.8 % and females at 10.9 %, against **actual** rates
  of 30.5 % and 10.9 %. The model largely reproduces a gap present in 1994 census income rather
  than inventing one — but it does reproduce it, and it slightly over-predicts for males.
  Precision is near-identical across the two groups (0.696 vs 0.690); recall is not (0.794 vs
  0.690), so high-earning women are missed more often than high-earning men. For a lead-ranking
  tool this is the gap that matters: it is a difference in *who gets contacted*.
- **`race`.** The 0.275 precision gap is dominated by `Other` (n = 68, precision 0.875) and
  `Amer-Indian-Eskimo` (n = 71, 0.600). At those sample sizes a handful of rows moves the number
  several points; the gap is reported rather than interpreted. Between the two groups large
  enough to compare, `White` (n = 6 231) and `Black` (n = 713), precision is 0.694 vs 0.753.
- **`age_group`.** The largest gap of all is almost entirely the signal: under-25s have a 1.3 %
  actual positive rate and 45-55s have 40.1 %. Age is a legitimate feature here and the model
  tracks it closely (predicted 0.010 vs 0.483).

**Calibration.** Brier 0.0856, with the reliability curve in
[`reports/calibration_curve.png`](../reports/calibration_curve.png). Good enough to rank; not
validated for use as a monetary expected value. If the probabilities are to be multiplied by a
margin, calibrate explicitly first.

**Feature importance** (permutation, on test): `capital_gain` 0.261, `marital_status` 0.135,
`education_num` 0.068, `age` 0.058, everything else below 0.04. The model leans heavily on one
feature that is zero for 91.9 % of people — which is also why the drift monitor needed a binning
strategy that can see it at all.

## Ethical considerations

- **The data encodes 1994 US structural inequality.** Income differences by sex and race in the
  training data are real historical measurements of a discriminatory labour market. A model that
  predicts them accurately is reproducing that structure, and accuracy is not a defence.
- **The application is allocative.** It decides who gets a sales call. The harm from a false
  negative falls on the customer (never offered a product they might want) and is invisible to
  everyone — including to any audit that only measures precision.
- **Proxy variables are unavoidable here.** `relationship`, `marital_status` and `occupation`
  all carry information about `sex`. Dropping the protected attributes does not make the model
  blind to them, which is exactly why they are retained for measurement.
- **No mitigation has been applied.** No reweighting, no threshold-per-group, no constrained
  optimisation. The gaps above are measured and published, not corrected; doing so would be a
  policy decision requiring the business's input on what parity means here.

## Caveats and recommendations

1. **Do not deploy this model.** It is a portfolio demonstration of engineering practice on a
   public dataset, and the dataset is 30 years old.
2. **Re-measure before trusting any number on new data.** Run `make drift` and compare PSI
   against the training reference. Two monitoring properties to know: the index's noise floor
   requires ~2 000 records before it is readable, and the conventional 0.1 / 0.25 thresholds are
   credit-scoring convention, not a property of this data — a +15-year age shift on 30 % of
   records reads only ≈ 0.07.
3. **One seed, one run.** Differences are point estimates. Treat gaps under ~0.01 PR-AUC as
   noise until repeated over several seeds.
4. **Known modelling weakness.** Categorical missingness is imputed with `most_frequent`, which
   destroys an informative signal: rows missing `workclass` have a 0.097 positive rate versus
   0.248 for the rest, and every row missing `workclass` also misses `occupation`. Replacing it
   with an explicit `"Missing"` category is the highest-value unapplied improvement.
5. **The API surface is narrower than the dataset.** `sex` and `race` are rejected with HTTP 422
   (`extra="forbid"`), so a caller cannot even send them. The schema's ranges and category lists
   are imported from the pandera contract, so the API's notion of a valid record cannot drift
   from the training-time one.
