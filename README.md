# income-mlops

[![CI](https://github.com/Joseph9202/income-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/Joseph9202/income-mlops/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/badge/managed%20with-uv-261230.svg)](https://github.com/astral-sh/uv)
[![Coverage](https://img.shields.io/badge/coverage-99.7%25-brightgreen.svg)](#tests)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

End-to-end MLOps project: predict whether a person's annual income exceeds **50K USD** from
census data, and serve that model behind a documented HTTP API — with a data contract, an
automatic quality gate, a container image, CI and drift monitoring.

```bash
make setup && make all     # reproduce everything from a clean clone (~12 min)
make serve                 # http://localhost:8000/docs
```

## Problem

A financial institution sells a premium product through outbound sales calls and has limited
capacity, so it must prioritise which customers to contact. Income is not in the CRM, so the
model estimates **P(income > 50K)** and the sales team works the list in score order.

A **false positive** costs one sales call. A **false negative** is a lost sale — strictly more
expensive, and invisible. The business has not supplied a cost matrix, so rather than inventing
one the project optimises a threshold-free ranking metric and then picks the threshold
explicitly on validation.

- **Primary metric: PR-AUC.** The classes are imbalanced (23.9 % positives), and ROC-AUC would
  be inflated by the abundant negatives the business does not care about.
- **Data:** OpenML [`adult`](https://www.openml.org/d/1590) v2 (48 842 rows, 14 features),
  fetched programmatically — no credentials, no manual downloads.
- **Success criterion:** beat logistic regression on **test** PR-AUC by a configurable margin,
  enforced as a gate that exits non-zero.

Full framing, cost-of-error table and metric justification:
[`docs/problem_statement.md`](docs/problem_statement.md).

## Results

Test set, read exactly once. Threshold **0.3510**, chosen on validation by `max_f1` and frozen
before test was touched. Both models get their own threshold, so the comparison is not biased by
a cut-off tuned for one of them.

| Metric | **LightGBM (tuned)** | Logistic regression | Difference |
| --- | --- | --- | --- |
| **PR-AUC** | **0.8379** | 0.7694 | **+0.0686** ✅ |
| ROC-AUC | 0.9316 | 0.9058 | +0.0257 ✅ |
| F1 | 0.7343 | 0.6880 | +0.0464 ✅ |
| Precision | 0.6952 | 0.6113 | +0.0840 ✅ |
| Recall | 0.7781 | 0.7867 | −0.0086 ❌ |
| Brier | 0.0856 | 0.1015 | −0.0159 ✅ |

A `DummyClassifier` sets the floor at PR-AUC 0.2393 — exactly the prevalence, as it must.

**Quality gate passed** (+0.0686 ≥ 0.0100) → version 1 promoted to `champion`. Of 7 327 test
customers: 1 364 true positives, 389 lost sales, 598 wasted calls, 4 976 correctly skipped.

LightGBM wins on ranking and calibration but **loses 0.9 points of recall** — the one metric the
business cares about most. At this threshold the extra precision buys 279 fewer wasted calls for
15 more lost sales; whether that trade is worth taking is a commercial decision, not a modelling
one, and it moves with the threshold rather than with the model. Full tables, curves, fairness
slices and permutation importance: [`reports/evaluation.md`](reports/evaluation.md).

## Architecture

```mermaid
flowchart TB
    A["OpenML adult v2<br/><i>make data</i>"] --> B["pandera contract<br/>stratified split 70/15/15<br/>seed 42 · SHA-256 recorded"]
    B --> C["preprocessor<br/>+ baselines<br/><i>make baseline</i>"]
    B --> D["Optuna 30 trials + LightGBM<br/>MLflow alias: challenger<br/><i>make train</i>"]
    C --> E{"quality gate<br/>test PR-AUC<br/>+0.0686 vs 0.0100"}
    D --> E
    E -->|fail| X["exit 1<br/>nothing promoted"]
    E -->|pass| F["alias: champion<br/>artifacts/model/model.joblib<br/><i>make evaluate · export</i>"]
    F --> G["FastAPI /predict<br/>no MLflow import<br/><i>make serve</i>"]
    G --> H["logs/predictions.jsonl"]
    H --> I["PSI drift report<br/><i>make drift</i>"]
    B -.->|"reference: train / val"| I

    %% Explicit text colour as well as fill: a light fill with the dark theme's
    %% white label text would be unreadable on GitHub.
    style E fill:#fff3cd,stroke:#856404,color:#3a2e00
    style X fill:#f8d7da,stroke:#721c24,color:#3a0d12
    style F fill:#d4edda,stroke:#155724,color:#0b2e14
```

Three properties worth naming:

- **The gate is a real branch.** A candidate that does not clear the margin is never promoted,
  `make export` finds no champion, and the pipeline stops. This fired for real: the first CI
  configuration lost to logistic regression and turned the whole workflow red.
- **The API never imports MLflow.** `make export` reads the `champion` alias once and writes a
  self-contained joblib artifact, so the serving image carries only sklearn, LightGBM, pandas
  and FastAPI. A test enforces this in a subprocess.
- **Monitoring reads what the service wrote.** Traffic goes over HTTP, not straight into the log
  file, so the drift report's input is exactly the record the app produces.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) — it installs Python 3.12 itself. Docker is optional.

```bash
make setup     # uv sync --all-extras --all-groups, create working directories
make all       # data → baseline → train → evaluate → export → test
make serve     # FastAPI on http://localhost:8000/docs
```

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' -d '{
  "age": 45, "education_num": 14, "hours_per_week": 55,
  "capital_gain": 15024, "capital_loss": 0,
  "workclass": "Private", "marital_status": "Married-civ-spouse",
  "occupation": "Exec-managerial", "relationship": "Husband",
  "native_country": "United-States"}'
# {"probability":0.9990,"prediction":1,"label":">50K","threshold":0.3510,"model_version":"1"}
```

Everything accepts `CONFIG=`; CI uses `CONFIG=configs/config.ci.yaml` (20 000-row sample,
8 trials, ~92 s end to end). `make help` lists every target. Containers:

```bash
make docker-build && make docker-up    # api on 8000, MLflow UI on 5000
make drift                             # simulate traffic, build reports/drift_report.md
```

## Repository layout

```
configs/       config.yaml (full) and config.ci.yaml (sampled, for CI)
data/          raw/ and processed/ parquet (git-ignored, regenerated by `make data`)
docs/          problem statement, EDA summary, model card, ADRs
notebooks/     01_eda.ipynb — exploration only, no project logic
reports/       figures, evaluation.md, drift_report.md
src/income_mlops/
  config.py           Pydantic-validated configuration (frozen, extra="forbid")
  logging_setup.py    shared logging, human-readable and JSON
  artifact.py         the two exported filenames, so serving never imports MLflow
  data/               ingestion, pandera schema, deterministic split
  features/           ColumnTransformer preprocessor
  models/             baselines, tuning, registry, evaluation, export, reports
  serving/            FastAPI app, Pydantic schemas, predictor
  monitoring/         traffic simulation, PSI, drift report
tests/         unit · data · model · api · monitoring
```

## Key decisions

Ten architecture decision records, each with the alternative that was rejected and why:
[`docs/decisions.md`](docs/decisions.md). The load-bearing ones:

| Decision | Why |
| --- | --- |
| **PR-AUC as primary metric** | Ranking problem with 24 % positives; ROC-AUC rewards ranking the abundant negatives |
| **LightGBM over logistic regression** | +0.069 test PR-AUC — but only because the gate measured it; complexity is not assumed to pay |
| **`sex` and `race` excluded, still measured** | `relationship` is a near-perfect proxy for `sex` (`Husband` 100 % male), so omission is not fairness. The report publishes per-group gaps instead |
| **Export joblib, do not read MLflow in production** | The serving image drops ~1.2 GB of training dependencies and gains no runtime dependency on a tracking database |
| **Configuration over constants** | One frozen Pydantic object; a typo in YAML fails loudly rather than silently reverting to a default |
| **The test set is read once** | Tuning, threshold and feature choices all use train/validation. `split_metadata.json` records SHA-256s so this is auditable |

## Tests

**344 tests, 99.7 % coverage, ~150 s, no network.** `fail_under = 80` makes `make test` and CI
exit non-zero below the threshold.

- A socket guard proves the suite is offline before asserting the data and model paths work
  behind it. `fetch_openml` appears in exactly one function, which is the only uncovered code.
- Synthetic fixtures encode a non-linear age effect and a capital-gain threshold on purpose. Had
  they been linear, logistic regression would be near-optimal, the tree could never win, and
  every quality-gate test would pass vacuously.
- The `main()` of each module is tested, because that is what the `Makefile` invokes.

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs four jobs: `lint`, `test`, a
full `pipeline` on the sampled config, and `docker`, which starts the stack and sends real HTTP
requests to the container — the one thing the Python suite cannot do.

## Monitoring

`make drift` posts traffic to a running API and builds [`reports/drift_report.md`](reports/drift_report.md)
from the service's own prediction log, comparing each feature against `train` by Population
Stability Index.

Two findings the default recipe would have hidden:

- **Decile binning is blind on this dataset.** `capital_gain` is 91.9 % zeros, so its deciles
  collapse to a single bin whose share is 100 % in every period — the model's most important
  feature (permutation importance 0.261) would score PSI 0.0000 however far it drifted. Giving
  every mass point its own bin takes a 30 % zero→gain shift from 0.0000 to **0.5809**.
- **The index has a noise floor.** At 500 records the 41 categories of `native_country` read PSI
  0.177 with no drift injected at all — a false alarm every run. Measured across 20 resamples,
  the floor drops to 0.036 at 2 000 records, which is why that is the sample size.

## Limitations

- **The data is a 1994 US census extract.** It represents no current population and encodes
  historical biases. This is a demonstration of engineering practice, not a deployable income
  or credit decision system. See [`docs/model_card.md`](docs/model_card.md).
- **The largest fairness gap is in the outcome, not the error.** Males are predicted `>50K` at
  34.8 % against females' 10.9 %, close to the actual rates (30.5 % / 10.9 %), so the model
  mostly reproduces the gap in the data rather than adding to it — but it does reproduce it.
  Precision parity by `sex` is good (gap 0.006); by `race` it is not (0.275).
- **Categorical missingness is imputed with `most_frequent`, which destroys signal.** Rows
  missing `workclass` have a 0.097 positive rate against 0.248 for the rest. A `"Missing"`
  constant is the highest-value unapplied improvement, and it is deliberately recorded as such
  rather than quietly fixed.
- **One training run, one seed.** Metric differences are reported without confidence intervals;
  a 5-seed repeat would be needed to call small gaps real.
- **Drift monitoring is simulated.** There is no real production traffic, and the report is
  built on demand rather than on a schedule.

## Next steps

Ordered by expected value, not by effort:

1. Replace `most_frequent` categorical imputation with an explicit `"Missing"` category and
   re-run the gate — the one change with a measured reason to expect a gain.
2. Calibrate explicitly (isotonic on validation) if the probabilities are ever used as expected
   values rather than as a ranking.
3. Repeat training over several seeds and report intervals instead of point estimates.
4. Schedule `make drift` in CI against a staging deployment, with the report as an artifact.
5. Add a cost matrix and choose the threshold by expected value once the business supplies the
   margin per sale and the cost per call.

## License

MIT — see [`LICENSE`](LICENSE).
