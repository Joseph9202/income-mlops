# CLAUDE.md

Guidance for Claude Code (and any contributor) working in this repository.

## Project

**income-mlops** — binary classification: predict whether a person's annual income exceeds
50K USD from census data (OpenML `adult`, version 2, fetched with
`sklearn.datasets.fetch_openml`; no credentials, no manual downloads).

**Business framing.** A financial institution wants to prioritise which customers to offer a
premium product. A false positive costs one sales call; a false negative is a lost sale.

**Primary metric:** PR-AUC (the classes are imbalanced).
**Secondary:** ROC-AUC, F1, precision, recall, Brier score.
**Success criterion:** beat logistic regression on test PR-AUC by a configurable margin.

## Commands

The `Makefile` is the only command interface. Every target accepts `CONFIG=`:

| Command | What it does |
| --- | --- |
| `make setup` | `uv sync --all-groups` + create working directories |
| `make data` | Download, validate (pandera) and split 70/15/15 |
| `make eda` | Re-execute `notebooks/01_eda.ipynb` in place |
| `make baseline` | Cross-validate dummy + logistic baselines, log to MLflow |
| `make train` | Optuna tuning + LightGBM training, register as `challenger` |
| `make evaluate` | Test-set evaluation, quality gate, promote to `champion` |
| `make export` | Copy the champion model to `artifacts/model/` |
| `make serve` | Run the FastAPI service on port 8000 |
| `make drift` | Simulate traffic and build the PSI drift report |
| `make test` | `pytest` with coverage |
| `make lint` | `ruff check` + `ruff format --check` + `mypy` |
| `make format` | Apply ruff fixes and formatting |
| `make all` | Full reproducible pipeline from scratch |
| `make mlflow-ui` | MLflow UI on port 5000 |

Run `make help` for the generated list. CI uses `CONFIG=configs/config.ci.yaml`
(20 000-row sample, 8 Optuna trials).

## Stack

Python 3.12 managed with **uv** (`pyproject.toml` + `uv.lock`; never pip or requirements.txt).
pandas 3 + pyarrow (parquet), scikit-learn (`Pipeline` + `ColumnTransformer`), LightGBM, Optuna,
pandera (data contracts), MLflow 3 (tracking + Model Registry on `sqlite:///mlflow.db`),
FastAPI + Pydantic v2 + uvicorn, pytest + pytest-cov + httpx, Docker multi-stage + compose,
GitHub Actions.

## Conventions

- **Language:** code, comments, docstrings and documentation in **English**.
- **Layout:** `src/income_mlops/`; all logic lives in modules, never in notebooks.
  Notebooks are for EDA only (`notebooks/01_eda.ipynb`).
- **Configuration:** everything comes from `configs/config.yaml`, validated by
  `src/income_mlops/config.py` (Pydantic, `extra="forbid"`, frozen). No hardcoded paths, seeds
  or hyperparameters. Load it with `load_config()`; override the file with
  `$INCOME_MLOPS_CONFIG`.
- **Reproducibility:** global seed **42**, taken from the config and passed explicitly to every
  stochastic component. `make all` must work from a clean clone.
- **Test set discipline:** `data/processed/test.parquet` is used **once**, in the final
  evaluation. Never for tuning, threshold selection or feature choices — those use train/val.
- **Style:** type hints everywhere, short testable functions, brief Google-style docstrings,
  `logging` via `income_mlops.logging_setup` (ruff's `T20` bans `print`).
- **Quality gates:** ruff and mypy clean; test coverage ≥ 80 %, enforced by
  `fail_under = 80` in `pyproject.toml` (currently 99.6 %).
- **Commits:** Conventional Commits, one commit per phase.
- **Library APIs:** verify against the installed version before use; do not guess parameters.
  Already verified here: `import pandera.pandas as pa`; `mlflow.sklearn.log_model(..., name=)`
  (`artifact_path` is deprecated); `MlflowClient.set_registered_model_alias` for
  challenger/champion aliases; `optuna_integration` is **not** installed, so CV pruning is done
  manually with `trial.report()` / `trial.should_prune()`.

## Data facts (verified against OpenML `adult` v2)

- 48 842 rows, 14 features, **23.93 % positives** (11 687 `>50K`).
- Version 2 **already publishes missing values as NaN** — there are zero literal `"?"` strings.
  `replace_missing_markers` is kept as a defensive no-op for other versions/raw UCI files.
- Missingness is confined to three columns: `workclass` (2 799), `occupation` (2 809),
  `native_country` (857). These are the only `nullable=True` columns in the contract.
- Source column `class` (`<=50K` / `>50K`) is renamed to `income` and encoded as int8 0/1.
- Text columns are stored as pandas `string` dtype (not `category`), which round-trips through
  parquet and validates against pandera's `str`.
- Observed ranges: age 17-90, `education_num` 1-16, `hours_per_week` 1-99,
  `capital_gain` 0-99 999 (top-coded), `capital_loss` 0-4 356, `fnlwgt` 12 285-1 490 400.
- Split sizes with seed 42: train 34 188 / val 7 327 / test 7 327, prevalence 0.2393 in all
  three. Byte-for-byte reproducible — `data/processed/split_metadata.json` records SHA-256s.

## Feature decisions (Phase 2, from `train` only)

10 model features; see `docs/eda_summary.md` for the finding behind each.

- **numeric:** `age`, `education_num`, `hours_per_week`, `capital_gain`, `capital_loss`
- **categorical:** `workclass`, `marital_status`, `occupation`, `relationship`, `native_country`
- **excluded:** `fnlwgt` (census sampling weight, corr -0.009), `education` (1:1 duplicate of
  `education_num`), `sex` and `race` (normative exclusion)
- **sensitive (reporting only):** `sex`, `race`

Two findings worth remembering:

- `relationship` is a **near-perfect proxy for `sex`** (`Husband` 100 % male, `Wife` 99.9 %
  female), so excluding `sex` is not sex-blindness. The project measures per-group metrics in
  Phase 5 instead of claiming fairness by omission.
- **Missingness is informative and nested**: every row missing `workclass` also misses
  `occupation` (1 983 rows), and their positive rate is 0.097 vs 0.248. `most_frequent`
  imputation destroys that signal — flagged as the top modelling improvement, not yet applied.

Figures use `src/income_mlops/plotting.py` (validated colourblind-safe palette), shared by the
notebook and the Phase 5 reports.

## Baseline results (Phase 3, 5-fold CV on `train`)

| Model | PR-AUC | ROC-AUC | F1 |
| --- | --- | --- | --- |
| Dummy (prior) | 0.2393 ± 0.0001 | 0.5000 | 0.0000 |
| Logistic regression | **0.7607 ± 0.0071** | 0.9031 | 0.6560 |

The dummy scores exactly the prevalence, as it must. **LightGBM has to beat PR-AUC 0.7607** by
`evaluation.pr_auc_margin` on test for the Phase 5 gate to pass.

Two implementation facts worth remembering:

- pandas `string` dtype breaks `SimpleImputer` (`TypeError: boolean value of NA is ambiguous`,
  because sklearn tests gaps with `X != X` and `pd.NA` is not booleanizable). The categorical
  branch starts with `normalize_text_dtypes`, a module-level function wrapped in
  `FunctionTransformer` so the pipeline stays picklable for the Phase 6 export.
- CV uses `CV_SCORERS` (explicit `make_scorer(..., zero_division=0)`), not scikit-learn's
  string scorer names, so cross-validated metrics match `compute_metrics` exactly. Otherwise
  the Phase 5 baseline-vs-candidate comparison would mix two slightly different definitions.

## Tuned model (Phase 4, 30 trials, 5-fold CV on `train`)

| | PR-AUC | ROC-AUC | F1 | Brier |
| --- | --- | --- | --- | --- |
| Logistic regression (CV) | 0.7607 | 0.9031 | 0.6560 | — |
| **LightGBM (CV)** | **0.8275** | — | — | — |
| LightGBM (validation) | 0.8314 | 0.9300 | 0.7100 | 0.0870 |

30 trials, **9 pruned**, ~6.5 min on the full dataset. Best params: `learning_rate` 0.0293,
`num_leaves` 24, `max_depth` 10; early stopping halted the final fit at iteration 478 of 500.
Registered as `income-classifier` v1, alias `challenger`.

The CV gap over logistic regression is **+0.067 PR-AUC**, far above
`evaluation.pr_auc_margin` (0.01) — but the gate is decided on **test**, in Phase 5.

Implementation facts:

- **MLflow 3 serialises sklearn models with `skops`, not pickle.** skops refuses to load types
  it is not told to trust, so `log_model` is called with `skops_trusted_types`
  (`SKOPS_TRUSTED_TYPES` in `train.py`). Keeping skops preserves the protection — falling back
  to pickle would not — and makes the pipeline's non-standard contents auditable in one place.
- **Pruning is manual** (`trial.report(running_mean, step=fold)` + `should_prune()`), since
  `optuna_integration` is absent. It prunes on exactly the quantity being optimised.
- **Early stopping needs pre-transformed data**, so `fit_final_pipeline` fits the preprocessor
  on train, transforms val, fits LightGBM with `eval_set`, then assembles the `Pipeline`. No
  validation statistic enters the preprocessor — val decides only when to stop adding trees.
- `ModelVersion.version` is an `int`; the registry helpers return `str` because versions end up
  in JSON metadata and `models:/` URIs.

## Test results (Phase 5 — test read exactly once)

Threshold **0.3510**, chosen on validation by `max_f1` and frozen before test was read.

| Metric | LightGBM | Logistic regression | Difference |
| --- | --- | --- | --- |
| **PR-AUC** | **0.8379** | 0.7694 | **+0.0686** ✅ |
| ROC-AUC | 0.9316 | 0.9058 | +0.0257 ✅ |
| F1 | 0.7343 | 0.6880 | +0.0464 ✅ |
| Precision | 0.6952 | 0.6113 | +0.0840 ✅ |
| Recall | 0.7781 | 0.7867 | -0.0086 ❌ |
| Brier | 0.0856 | 0.1015 | -0.0159 ✅ |

**Quality gate PASSED** (+0.0686 ≥ 0.0100 margin) → version 1 promoted to `champion`.
Confusion matrix: 1 364 TP, 389 FN (lost sales), 598 FP (wasted calls), 4 976 TN.

Largest fairness gaps (groups ≥ 50 test rows): `age_group` predicted-rate 0.473,
`race` precision 0.275, `sex` predicted-rate 0.239 (male 34.8 % vs female 10.9 %, against
actual rates of 30.5 % and 10.9 %). Full tables in `reports/evaluation.md`.

Permutation importance on test: `capital_gain` 0.261, `marital_status` 0.135,
`education_num` 0.068, `age` 0.058 — the rest below 0.04.

Implementation fact: **MLflow 3 stores logged models as first-class entities**, not under the
run's artifact path (`list_artifacts(run_id)` is empty). The registry must use the
`models:/<model_id>` URI returned by `log_model`; a hand-built `runs:/<run_id>/model` works by
mapping but breaks when the artifact root and the tracking DB disagree.

## Serving (Phase 6)

`make export` reads the `champion` alias **once** and writes a self-contained directory:

```
artifacts/model/model.joblib   1.3 MB — the fitted sklearn pipeline
artifacts/model/metadata.json  version, threshold, test metrics, data SHA-256s, timestamp
```

**The API never imports MLflow.** The artifact is joblib, not the MLflow model format, so the
serving container needs only sklearn + lightgbm + pandas + fastapi. A test asserts this by
monkeypatching `mlflow.sklearn.load_model` to raise and then loading and predicting anyway.

Endpoints: `GET /health` (200 + `degraded` when no model, so a container does not crash-loop),
`GET /model-info`, `POST /predict`, `POST /predict/batch` (≤ `serving.max_batch_size`).
Model path is `$MODEL_PATH`, falling back to `serving.model_path`.

`serving/schemas.py` imports its ranges and category Literals from `data/schema.py`, so the
API's notion of a valid record cannot drift from the pandera contract. `sex` and `race` are not
part of the API surface at all; `extra="forbid"` rejects them with 422.

Verified against a real uvicorn server: high-earner profile → 0.9989, low-earner → 0.0015,
`age: 5` → 422, `X-Request-ID` echoed, JSON logs with `duration_ms`, and
`logs/predictions.jsonl` appended per prediction (the Phase 10 drift input).

## Test suite (Phase 7)

**344 tests, 99.7 % coverage, 148 s, no network.** `fail_under = 80` in `pyproject.toml` makes
`make test` and CI exit non-zero below the threshold — verified by running with
`--cov-fail-under=99.9`, which exits 1 while every test still passes.

| Directory | What it covers |
| --- | --- |
| `tests/unit/` | config validation, preprocessor, metrics, plotting, MLflow URI resolution, CLI entry points, offline guard, compose/Dockerfile invariants |
| `tests/data/` | pandera contract against purpose-built corrupt frames, ingest transforms, split determinism and hashes |
| `tests/model/` | baselines, tuning, training determinism, registry aliases, evaluation, quality gate, export |
| `tests/api/` | TestClient: health, model-info, predict, batch limits, validation, request ids, prediction log |
| `tests/monitoring/` | PSI against hand-computed values, mass-point binning, traffic simulation and the drift report, end to end through the real service |

Principles worth keeping:

- **No network.** `tests/unit/test_offline.py` installs a socket guard and proves it blocks a
  real connection before asserting the data and model paths work behind it. `fetch_openml`
  appears only in `data/ingest.py`, and its one network function is the only uncovered code.
- **Synthetic fixtures are non-linear on purpose.** `make_adult_frame` encodes an inverted-U
  age effect and a capital-gain threshold, mirroring the Phase 2 findings. Without them
  logistic regression is near-optimal on the fixture, the tree can never win, and every
  quality-gate test would pass vacuously.
- **The entry points are tested.** `main()` in each module is what `make` invokes, so a rename
  would break the Makefile silently; `tests/unit/test_entry_points.py` patches out the heavy
  work and checks only the wiring, including that a failed gate exits 1.
- Timing was measured before adding slow-test markers: the slowest test is 4.7 s, so the
  markers were deliberately **not** added.

## Packaging (Phase 8)

**Dependencies are split so the serving image is genuinely lean:**

- `project.dependencies` — what the API needs at runtime (464 MB installed)
- `[project.optional-dependencies] training` — mlflow, optuna, matplotlib (1.1 GB installed)

`make setup` installs `--all-extras --all-groups`; the API image installs neither.

This exposed a real defect: `serving/app.py` used to import MLflow transitively
(`predictor.py` → `models/export.py` → `mlflow`), so the Phase 6 claim held at the network
level but not at the import level. The two artifact filenames moved to `income_mlops/artifact.py`
and `tests/api/test_import_isolation.py` now runs the import in a subprocess and asserts that
mlflow, optuna, matplotlib and seaborn stay out — including a guard-the-guard case.

`Dockerfile` has two targets from one file: `api` (non-root uid 10001, `libgomp1` for
LightGBM's OpenMP runtime, HEALTHCHECK via urllib so no curl is needed, `artifacts/model/`
baked in) and `mlflow` (the tracking UI, which does install the training extra).

**Verified against the running stack:** `income-mlops-api` 694 MB vs `income-mlops-mlflow`
1.87 GB, `/health` 200 and `healthy`, high-earner profile → 0.9989 and low-earner → 0.0015
(bit-identical to the Phase 6 uvicorn run), batch of 2, `age: 5` → 422, `sex` → 422,
`X-Request-ID` echoed, JSON logs with `duration_ms`, MLflow UI 200 on 5000, and `mlflow`,
`optuna`, `matplotlib`, `seaborn` all absent from the API image while sklearn, LightGBM and
FastAPI are present.

Building the image found two defects that no offline check could have caught:

- **The wheel build failed on a missing `README.md`.** `pyproject.toml` declares it as the
  package readme, so `uv sync` cannot build the project without it. It is copied in the
  source layer, not the dependency layer, so editing it does not re-resolve dependencies.
- **The container could not write `logs/predictions.jsonl`.** A bind mount keeps the host's
  ownership (uid 1000), so the image's own uid 10001 got `PermissionError` on every
  prediction — requests still returned 200, and the drift report's only input was silently
  lost. The Dockerfile's claim that "a fixed uid keeps bind-mounted logs predictable" was
  exactly backwards. compose now runs the api as `${DOCKER_UID:-10001}:${DOCKER_GID:-10001}`,
  exported by the Makefile, keeping the image's non-root uid as the fallback.
  `tests/unit/test_compose_config.py` guards both fixes.

⚠️ **The host needed an AppArmor fix to build at all**, unrelated to the project: Docker is
installed as a snap, and `snap.docker.dockerd` was denied all outbound network because the
kernel mediates at `network_v9` while `apparmor_parser` is 4.0.1 (v8 only), so the profile's
enumerated `network inet,` rules do not grant the finer permission. Snaps with a bare
`network,` rule are unaffected, which is why containers and other snaps worked. Adding
`network,` to `/var/lib/snapd/apparmor/profiles/snap.docker.dockerd` and reloading it fixes
it until the next `snap refresh`. Nothing in this repository depends on that.

## Continuous integration (Phase 9)

`.github/workflows/ci.yml` runs on push to `main`, on every pull request and on demand, with
`concurrency` cancelling superseded runs. Four jobs, pinned to `actions/checkout@v7`,
`astral-sh/setup-uv@v10.4.2`, `actions/upload-artifact@v7` and `actions/download-artifact@v8`
(upload v7 and download v8 share the same `@actions/artifact` 6.x backend):

⚠️ **A release tag is not a moving major tag, and assuming otherwise broke the first real run.**
`setup-uv` was pinned to `@v10` because the releases endpoint reported `v10.4.2`. But
`astral-sh/setup-uv` **stopped publishing moving major tags after `v7`** — `@v10` does not
exist, so all three jobs died in *Set up job* before a single line of project code ran:

```
Unable to resolve action `astral-sh/setup-uv@v10`, unable to find version `v10`
```

`actions/checkout`, `upload-artifact` and `download-artifact` do publish major tags, which is why
only this one failed. The claim that the versions were "checked against the GitHub API, not
guessed" was half true: the *releases* endpoint was checked, the *tags* endpoint — the one that
says what `@v10` resolves to — was not. Check `/tags` when pinning a major, or pin the full
release.

| Job | What it proves |
| --- | --- |
| `lint` | `ruff check`, `ruff format --check`, `mypy src tests` |
| `test` | `make test`, which exits non-zero below `fail_under = 80` |
| `pipeline` | `data → baseline → train → evaluate → export` on the sampled config, then asserts `metadata.json` parses and carries the keys serving depends on |
| `docker` | builds both targets from the pipeline's exported model, starts the stack, waits for `healthy`, and sends real HTTP requests through the published port |

**Verified green on GitHub** (run 49333336944, commit `e6aa408`, 3 min 30 s wall clock):
`lint` 43 s, `pipeline` 55 s, `docker` 109 s, `test` 145 s — all four jobs passing, including the
container smoke test over a real socket.

The `docker` job `needs: [pipeline]` and takes the model through `upload-artifact`, because the
api image bakes `artifacts/model/` in. Its smoke test is deliberately the one thing the Python
suite cannot do: a request over a socket to a container, plus an assertion that
`logs/predictions.jsonl` grew on the host — the bind-mount defect from Phase 8 silently
swallowed exactly that while still returning 200.

**The CI config was broken and the workflow run proved it.** With the original 3 000-row sample,
3 trials and `n_estimators: 100`, LightGBM scored test PR-AUC 0.7689 against logistic
regression's 0.7982: the quality gate failed, nothing was promoted, and `make export` had no
champion — so the `docker` job could never have run. The gate's 0.0 margin had been set to
accommodate that, which made the pipeline's only quality assertion vacuous.

Fixed by measurement rather than by relaxing the gate. Sampled runs, seed 42, gate margin 0.0:

| Sample | Trials | Estimators | Wall time | Improvement over logistic |
| --- | --- | --- | --- | --- |
| 3 000 | 3 | 100 | ~60 s | **-0.0292 (FAIL)** |
| 10 000 | 5 | 300 | 44 s | +0.0645 |
| 15 000 | 5 | 300 | 44 s | +0.0505 |
| **20 000** | **8** | **500** | **63 s** | **+0.0658** |

`configs/config.ci.yaml` now uses 20 000 rows, 8 trials and production's `n_estimators: 500`,
and its `pr_auc_margin` is **0.01, the same as production** — with +0.0658 measured there is six
times the headroom, and the gate is a real assertion again. The sample and the seed are fixed,
so the number is reproducible run to run; it would only move if a library version changed, which
is a signal worth failing on. End to end, `data → export` takes **92 s** locally.

`tests/unit/test_config.py` now asserts that CI never runs to a weaker standard
(`pr_auc_margin >= production`, same threshold strategy, identical feature lists), so the
shortcut that caused this cannot be reintroduced quietly.

## Drift monitoring (Phase 10)

`make drift` posts traffic to a running API and then builds `reports/drift_report.md`. Traffic
goes over HTTP rather than straight into the log file, so the monitoring input is exactly the
record the service writes; `simulate_traffic` reads feature columns only and never the label, so
using the held-out split as a traffic source takes no decision from it.

**Decile binning does not work on this dataset, and that is measured, not assumed.** Four of the
five numeric features produce duplicate decile edges on `train`:

```
capital_gain   [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 99999]   91.9 % zeros
capital_loss   [0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  4356]   95.2 % zeros
hours_per_week [1, 24, 35, 40, 40, 40, 40, 40, 48, 55, 99]
education_num  [1, 7, 9, 9, 9, 10, 10, 11, 13, 13, 16]
```

Dropping duplicates leaves `capital_gain` — the model's **most important feature** (permutation
importance 0.261) — with a single bin whose share is 100 % in every period, so its PSI would be
exactly 0 however far it drifted. `psi.py` therefore gives any value holding ≥ `1 / psi_bins` of
the reference its own bin and quantile-splits the rest: `capital_gain` gets one bin for its zeros
plus eight covering the tail, and a shift of 30 % of the zeros into non-zero gains now reads
0.5809 → `drift` instead of 0.0000.

**The index has a noise floor, and at the original sample size it dominated.** Resampling
undrifted records 20 times at each size, against `train`:

| Records | `native_country` noise p50 / p95 | `hours_per_week` with injected shift |
| ---: | ---: | ---: |
| 500 | **0.177 / 0.233** | 0.177 |
| 2 000 | 0.036 / 0.047 | 0.152 |

At 500 records the 41 categories of `native_country` alone read 0.177 with **no drift injected
at all** — above the watch line and nearly at the drift line, a false alarm every single run. The
first report built at that size duly flagged it. `drift_sample_size` is therefore 2 000, where
signal and noise are an order of magnitude apart.

The converse is also recorded in the report: `age` shifted by +15 years on 30 % of records reads
≈ 0.07, fifteen times its noise floor yet still below the 0.1 watch line. The 0.1 / 0.25 pair is
credit-scoring convention, not a property of this data.

Other decisions:

- Features are compared against `train`; **predicted probabilities against `val`**, because
  scoring `train` is in-sample and over-confident, and the index would report that artefact as
  drift. `test` is not touched.
- Missing values are their own bin rather than dropped — Phase 2 found missingness informative
  (positive rate 0.097 against 0.248), so a change in how often fields arrive empty is drift.
- Out-of-range values land in the outer bins rather than being discarded, which would understate
  drift.
- Injected shifts are clipped to the pandera contract's ranges. A 422 never reaches the
  prediction log, so unclipped drift would silently fail to arrive; a test asserts that clipping
  is actually exercised.

Tests live in `tests/monitoring/` (66 of them). The index is checked against a hand-computed
value, not against whatever the implementation returns, and `test_drift.py` runs the real
service through `TestClient` so the log format the report parses is the one the app writes.

Packaging fix found here: the distribution had **no `py.typed` marker**, so mypy treated
`income_mlops` as untyped when checking `tests/`, silently skipping analysis of code that
imported it as a module object. Adding `src/income_mlops/py.typed` (verified present in the
built wheel) turned up 218 further type errors that had never been checked.

## Documentation (Phase 11)

Four documents, each with one job, so none of them repeats another:

| File | Audience and job |
| --- | --- |
| `README.md` | Two-minute read: problem, test results, Mermaid pipeline diagram, three-command quick start, layout, decisions table, limitations, next steps |
| `docs/problem_statement.md` | Why PR-AUC, the cost-of-error table, the success criterion (written in Phase 1) |
| `docs/eda_summary.md` | The finding behind each feature decision (Phase 2) |
| `docs/model_card.md` | Mitchell et al. structure: intended use, **out-of-scope uses**, per-group metrics, ethical considerations, caveats |
| `docs/decisions.md` | Ten ADRs, each naming the rejected alternative and the evidence that settled it |

Decisions recorded here rather than left implicit:

- **The README leads with what the gate measured, not with the model.** The LightGBM-vs-logistic
  table includes the one row where LightGBM *loses* (recall, -0.0086) and says what the trade buys
  (279 fewer wasted calls for 15 more lost sales). A results table that only shows wins is the
  thing an interviewer discounts.
- **The Mermaid diagram was rendered before being committed**, with `@mermaid-js/mermaid-cli`
  driving the system Chrome. The first version was `flowchart LR` with `direction TB` subgraphs:
  Mermaid **ignores a subgraph's direction when edges cross its boundary**, so it laid out 1 400 px
  wide by 165 px tall — scaled to GitHub's column width, the labels would have been ~6 px. The
  committed version is `flowchart TB` with fewer nodes, 681 × 1 291. Node fills also carry an
  explicit `color:`, because GitHub's dark theme would otherwise put white label text on a light
  fill.
- **ADR-010 exists to keep a known defect visible.** `most_frequent` categorical imputation
  destroys informative missingness (positive rate 0.097 vs 0.248). Fixing it at documentation time
  would have invalidated every reported number, so it is recorded as accepted-with-a-known-cost and
  listed first in the README's next steps.
- **`LICENSE` was missing.** The README had claimed MIT since Phase 0 with no licence file and no
  `license` field in `pyproject.toml`. Both now exist, and because `license-files = ["LICENSE"]`
  makes the wheel build depend on the file, the Dockerfile needed `COPY README.md LICENSE ./` — the
  same defect class that broke the Phase 8 image build on a missing `README.md`.
  `tests/unit/test_compose_config.py` now derives the required files **from `pyproject.toml`**
  instead of hardcoding `README.md`, so adding a third metadata file cannot reintroduce it.

## Phase status

| Phase | Scope | Status |
| --- | --- | --- |
| 0 | Setup: uv, layout, config, tooling, Makefile | ✅ Done |
| 1 | Problem statement, ingestion, pandera schema, split | ✅ Done |
| 2 | EDA notebook and feature decisions | ✅ Done |
| 3 | Preprocessor and baselines | ✅ Done |
| 4 | LightGBM + Optuna, MLflow registry (`challenger`) | ✅ Done |
| 5 | Evaluation, fairness slices, quality gate (`champion`) | ✅ Done |
| 6 | Model export and FastAPI service | ✅ Done |
| 7 | Full test suite, 80 % coverage gate | ✅ Done |
| 8 | Docker multi-stage + compose | ✅ Done |
| 9 | GitHub Actions CI | ✅ Done |
| 10 | Drift monitoring (PSI) | ✅ Done |
| 11 | README, model card, ADRs | ✅ Done |

All eleven phases are complete.

**Verified from a clean clone** (`git clone` into a scratch directory, then `make all`):
exit 0 in **5 min 20 s**, 344 tests passing, and every number in the documentation reproduced
exactly — dummy 0.2393, logistic CV 0.7607, LightGBM CV 0.8275 (30 trials, 9 pruned), validation
0.8314, test 0.8379 vs 0.7694 → gate PASS +0.0686. `artifacts/model/metadata.json` and
`reports/evaluation.md` are byte-identical to the committed ones apart from their timestamps.
