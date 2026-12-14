# Architecture decision records

One record per decision that would be expensive to reverse or that a reader would otherwise
have to reverse-engineer from the code. Each states the alternative that was rejected and what
evidence settled it. Decisions that were made *by measurement* say what was measured.

| # | Decision | Status |
| --- | --- | --- |
| [001](#adr-001--pr-auc-as-the-primary-metric) | PR-AUC as the primary metric | Accepted |
| [002](#adr-002--lightgbm-over-logistic-regression-decided-by-a-gate-not-by-assumption) | LightGBM over logistic regression, decided by a gate | Accepted |
| [003](#adr-003--exclude-sex-and-race-as-features-but-keep-measuring-them) | Exclude `sex` and `race` as features, keep measuring them | Accepted |
| [004](#adr-004--export-a-joblib-artifact-instead-of-reading-mlflow-in-production) | Export a joblib artifact instead of reading MLflow in production | Accepted |
| [005](#adr-005--one-frozen-pydantic-config-no-constants-in-code) | One frozen Pydantic config, no constants in code | Accepted |
| [006](#adr-006--a-pandera-contract-at-the-boundary-shared-with-the-api-schema) | A pandera contract at the boundary, shared with the API schema | Accepted |
| [007](#adr-007--choose-the-threshold-on-validation-and-freeze-it) | Choose the threshold on validation and freeze it | Accepted |
| [008](#adr-008--mass-point-aware-psi-binning-instead-of-deciles) | Mass-point-aware PSI binning instead of deciles | Accepted |
| [009](#adr-009--prune-optuna-trials-manually) | Prune Optuna trials manually | Accepted |
| [010](#adr-010--keep-most_frequent-imputation-and-document-it-as-a-known-defect) | Keep `most_frequent` imputation and document it as a known defect | Accepted, with a known cost |

---

## ADR-001 — PR-AUC as the primary metric

**Context.** 23.9 % of rows are positive. The deliverable is a *ranked list* of leads, not a set
of labels: the sales team works down the list until capacity runs out. Accuracy is unusable — a
constant `<=50K` predictor scores 76 % while finding nobody.

**Decision.** PR-AUC (average precision) is the primary metric. ROC-AUC, F1, precision, recall
and Brier are reported alongside but decide nothing.

**Why not ROC-AUC**, the conventional default for this dataset: it rewards correctly ordering the
abundant negatives, which the business does not care about, and the inflation is visible in the
numbers here — ROC-AUC separates the two models by 0.026 where PR-AUC separates them by 0.069.

**Why not a cost-weighted metric**, which would match the asymmetric error costs more directly:
it needs a margin-per-sale and a cost-per-call that the business has not supplied. Inventing them
would hide a business assumption inside a technical metric. Instead the project optimises a
threshold-free ranking metric and makes the threshold an explicit, separately documented choice
(ADR-007) — the cost matrix can be added later without retraining.

**Consequence.** The no-skill floor is 0.239, not 0.5, so every PR-AUC in this repository must be
read against the prevalence.

---

## ADR-002 — LightGBM over logistic regression, decided by a gate, not by assumption

**Context.** Gradient boosting is the default answer for tabular data, which is exactly why it
should not be assumed. A tuned LightGBM costs ~6.5 minutes of Optuna search, a second set of
hyperparameters to maintain, and an OpenMP runtime in the serving image.

**Decision.** Train both. LightGBM ships **only if** it beats logistic regression on *test*
PR-AUC by ≥ `evaluation.pr_auc_margin` (0.01). `make evaluate` exits non-zero otherwise, nothing
is promoted to `champion`, and `make export` has no model to export.

**Evidence.** 5-fold CV on train: 0.8275 vs 0.7607. Test: **0.8379 vs 0.7694, +0.0686** — nearly
seven times the margin. Gate passed; version 1 promoted.

**That the gate is real was proven by it failing.** The first CI configuration (3 000-row sample,
3 trials, `n_estimators: 100`) produced test PR-AUC 0.7689 for LightGBM against 0.7982 for
logistic regression: the gate failed, nothing was promoted, the export step had no champion and
the container job could not run. The margin had been set to 0.0 to accommodate exactly that,
making the pipeline's only quality assertion vacuous. It was fixed by measuring which sample size
reproduces the full dataset's ordering (20 000 rows, 8 trials, +0.0658) and raising CI's margin
to production's 0.01 — not by relaxing the gate. A test now asserts CI never runs to a weaker
standard than production.

**Consequence.** The honest statement about this project is not "LightGBM is better", it is "on
this data, at this sample size, LightGBM measured better by 0.069, and the pipeline refuses to
ship it if that stops being true."

---

## ADR-003 — Exclude `sex` and `race` as features, but keep measuring them

**Context.** The application is allocative: it decides who receives a sales call. Both attributes
are strongly associated with the 1994 target.

**Decision.** Neither is a model feature. Both are retained in the processed data and reported
per group in `reports/evaluation.md`. Neither is part of the API surface at all — `extra="forbid"`
rejects them with HTTP 422, so a caller cannot even send them.

**Why not "use them, they are predictive".** Conditioning a commercial offer explicitly on a
protected attribute is the thing to avoid, independent of accuracy.

**Why this is not a fairness claim.** The EDA found `relationship` to be a near-perfect proxy for
`sex`: `Husband` is 100 % male, `Wife` 99.9 % female. Dropping a column removes the audit trail,
not the information. The measured consequence is in the report: males are predicted `>50K` at
34.8 % against females' 10.9 %, with actual rates of 30.5 % and 10.9 %. Recall differs by 0.104
and precision by 0.006 — high-earning women are missed more often than high-earning men, which
for a contact list is the gap that matters.

**Why not drop `relationship` too.** Its own permutation importance on test is below 0.04, so
dropping it would cost little — but it would not help either. The household-role information it
carries is largely duplicated by `marital_status`, which is the **second most important feature**
(0.135). Removing every column correlated with `sex` would mean removing `marital_status`,
`occupation` and `hours_per_week` as well, i.e. the model. The alternative chosen is measurement,
which keeps the trade-off visible instead of claiming it away.

**Consequence.** No mitigation is applied. The gaps are published, not corrected; what parity
should mean here is a policy decision the business has not made.

---

## ADR-004 — Export a joblib artifact instead of reading MLflow in production

**Context.** MLflow 3 is the tracking and registry layer. The obvious serving design is
`mlflow.sklearn.load_model("models:/income-classifier@champion")` at API start-up.

**Decision.** `make export` reads the `champion` alias **once**, offline, and writes a
self-contained directory: `model.joblib` plus `metadata.json` (version, threshold, test metrics,
data SHA-256s, timestamp). The API loads that and never imports MLflow.

**Why.** Three distinct reasons:

1. **Dependency weight.** The training extra (mlflow, optuna, matplotlib) is ~1.1 GB installed.
   The measured images are 694 MB (api) against 1.87 GB (mlflow UI).
2. **Runtime coupling.** Reading the registry at start-up makes a SQLite tracking database a
   production dependency, and an alias that moves can change a running service's behaviour
   without a deployment.
3. **Auditability.** `metadata.json` pins what is being served to the exact data that produced
   it. The threshold travels with the model rather than living in two places.

**How it is enforced, not just claimed.** This design was asserted from Phase 6 but was false at
the import level: `serving/app.py` reached MLflow transitively through
`predictor.py` → `models/export.py`. The two artifact filenames moved to
`income_mlops/artifact.py`, and `tests/api/test_import_isolation.py` now runs the import in a
subprocess and asserts `mlflow`, `optuna`, `matplotlib` and `seaborn` are absent from
`sys.modules` — including a guard-the-guard case, so the test cannot pass vacuously. A second
test monkeypatches `mlflow.sklearn.load_model` to raise and then loads and predicts anyway.

**Consequence.** Promoting a new champion requires re-running `make export` and rebuilding the
image. That is a deliberate trade: deployment is explicit rather than implicit.

---

## ADR-005 — One frozen Pydantic config, no constants in code

**Decision.** Everything tunable lives in `configs/config.yaml`, validated by `config.py` into
frozen Pydantic v2 models with `extra="forbid"`. Paths, the seed, hyperparameter ranges, split
ratios, feature lists, thresholds and monitoring parameters all come from there. `CONFIG=` on any
`make` target, or `$INCOME_MLOPS_CONFIG`, swaps the file.

**Why `extra="forbid"` specifically.** The failure mode being designed out is a silent one: a
mistyped YAML key that is ignored, leaving the code running on a default while the file says
otherwise. With `extra="forbid"` it raises at load time.

**Why frozen.** A config object is passed through every module. Mutating it mid-run would make a
"reproducible" pipeline depend on call order.

**Consequence.** The CI config is a second file rather than a set of flags, and a test asserts it
cannot be weaker than production: same threshold strategy, same feature lists,
`pr_auc_margin >= production`. That test exists because the shortcut it forbids was actually
taken once (ADR-002).

---

## ADR-006 — A pandera contract at the boundary, shared with the API schema

**Decision.** `data/schema.py` defines a pandera `DataFrameSchema` with per-column dtypes,
ranges and nullability, applied immediately after ingestion. `serving/schemas.py` imports its
ranges and category `Literal`s from that same module.

**Why share them.** Two independent definitions of "a valid record" drift apart, and the drift is
silent: the API would accept a record the training data never contained, or reject one it did.
Importing means the API's notion of validity cannot diverge from the contract's.

**What the contract encodes** (verified against the data, not assumed): exactly three nullable
columns — `workclass`, `occupation`, `native_country`; `age` 17-90, `education_num` 1-16,
`hours_per_week` 1-99, `capital_gain` top-coded at 99 999. Text columns are pandas `string`
dtype, not `category`, because `string` round-trips through parquet and validates against
pandera's `str`.

**Consequence.** A deliberate one, exploited by the drift simulator: injected drift must be
clipped to the contract's ranges, because an out-of-range request returns 422 and never reaches
the prediction log — unclipped drift would silently fail to arrive. A test asserts the clipping
is actually exercised rather than merely present.

---

## ADR-007 — Choose the threshold on validation and freeze it

**Decision.** The operating threshold is selected on the **validation** split by maximising F1
(`evaluation.threshold_strategy`), written into the evaluation report and the exported metadata,
and only then is the test set read. The baseline gets its own threshold, chosen the same way.

**Why not 0.5.** It is an arbitrary cut for an imbalanced problem with asymmetric costs. The
selected value is 0.3510, which trades precision for recall in the direction the business
actually loses money.

**Why the baseline gets its own threshold.** Comparing a tuned threshold against a default one
measures the threshold, not the model.

**Why not on test.** Choosing a cut-off on the data used to report performance inflates every
threshold-dependent metric. The test set is read once, in `models/evaluate.py`, and contributes
to no decision — recorded with SHA-256s in `data/processed/split_metadata.json` so the claim is
auditable rather than a promise.

---

## ADR-008 — Mass-point-aware PSI binning instead of deciles

**Context.** Population Stability Index is conventionally computed over deciles of the reference
distribution.

**Decision.** `monitoring/psi.py` gives any value holding ≥ `1 / psi_bins` of the reference its
own bin and quantile-splits the remainder. Missing values get their own bin rather than being
dropped; out-of-range values land in the outer bins rather than being discarded.

**Why — measured, not assumed.** Four of five numeric features produce duplicate decile edges on
`train`:

```
capital_gain   [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 99999]   91.9 % zeros
capital_loss   [0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  4356]   95.2 % zeros
hours_per_week [1, 24, 35, 40, 40, 40, 40, 40, 48, 55, 99]
education_num  [1, 7, 9, 9, 9, 10, 10, 11, 13, 13, 16]
```

Dropping duplicate edges leaves `capital_gain` — the model's most important feature, permutation
importance 0.261 — with a **single bin whose share is 100 % in every period by construction**.
Its PSI would be exactly 0.0000 however far it drifted: the monitor blind precisely where the
model is most sensitive. With mass-point binning, shifting 30 % of the zeros into non-zero gains
reads **0.5809 → `drift`**.

**Related measurement: the index has a noise floor.** Resampling undrifted records 20 times at
each size against `train`, `native_country` (41 categories) reads p50 **0.177** / p95 0.233 at
500 records with no drift injected at all — above the watch line, a false alarm every run. At
2 000 records the floor is 0.036 against a 0.152 signal, so `drift_sample_size` is 2 000. The
converse is recorded too: `age` shifted +15 years on 30 % of records reads ≈ 0.07, fifteen times
its noise floor yet still below the 0.1 watch line. **The 0.1 / 0.25 thresholds are
credit-scoring convention, not a property of this data.**

**Also decided here.** Features are compared against `train`; predicted probabilities against
**`val`**, because scoring `train` is in-sample and over-confident and the index would report
that artefact as drift. `test` is not touched.

---

## ADR-009 — Prune Optuna trials manually

**Context.** The usual way to prune a LightGBM study is `LightGBMPruningCallback` from
`optuna_integration`, which is a separate package and is not installed.

**Decision.** Report the running mean CV PR-AUC after each fold with `trial.report(value, fold)`
and raise `optuna.TrialPruned()` on `trial.should_prune()`.

**Why not add the dependency.** The callback prunes on LightGBM's own evaluation metric at the
boosting-iteration level; this prunes on **exactly the quantity being optimised** — the
cross-validated PR-AUC the gate later compares. It is ~6 lines and removes a dependency whose
version has to track both Optuna's and LightGBM's.

**Evidence it works.** 30 trials, **9 pruned**, ~6.5 minutes on the full dataset.

**Related.** Early stopping needs pre-transformed data, so `fit_final_pipeline` fits the
preprocessor on train, transforms val, fits LightGBM with `eval_set`, and *then* assembles the
`Pipeline`. No validation statistic enters the preprocessor — validation decides only when to
stop adding trees.

---

## ADR-010 — Keep `most_frequent` imputation and document it as a known defect

**Context.** The EDA found missingness to be informative and structurally nested: every row
missing `workclass` also misses `occupation` (1 983 rows), and their positive rate is **0.097
against 0.248** for the rest. `SimpleImputer(strategy="most_frequent")` replaces that signal with
the modal category, erasing it.

**Decision.** Ship v1 with `most_frequent`, state the cost in the README, the model card and the
EDA summary, and list the fix as the top modelling improvement — rather than applying it
silently.

**Why.** Changing the imputation changes the model, which means re-running tuning, the gate, the
threshold, the export and every reported number. The point of this phase sequence is that each
reported figure corresponds to a pipeline that was actually run; a last-minute improvement whose
effect was never measured against the gate would be the kind of undocumented change the gate
exists to prevent. The honest artifact is a known, quantified, reproducible weakness.

**What the fix is.** `SimpleImputer(strategy="constant", fill_value="Missing")`, which turns the
gap into a category the tree can split on, then re-run `make all` and read the gate's verdict.

**Status.** Accepted with a known cost, and first on the README's next-steps list.
