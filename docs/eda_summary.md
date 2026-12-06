# EDA summary

All numbers below come from the **training split only** (34 188 rows). The validation and test
splits were never loaded, so every feature decision here is independent of the data used to
estimate performance. Full analysis with figures: [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb).

Each finding states the decision it produced and where that decision is encoded.

---

## 1. The target is moderately imbalanced — accuracy is not a usable metric

23.93 % of training rows are `>50K` (8 181 of 34 188), a 3.18 : 1 negative-to-positive ratio.

A model that always predicts `<=50K` scores **76 % accuracy** while finding zero customers, so
accuracy would reward exactly the behaviour the business wants to avoid. The imbalance is not
severe enough to justify resampling or class weights as a default.

> **Decision.** PR-AUC is the primary metric (no-skill floor = 0.239). The decision threshold is
> chosen explicitly on the validation set rather than left at 0.5.
> *Encoded in:* `evaluation.threshold_strategy`, and the Phase 5 quality gate.

---

## 2. Missingness is informative and structurally nested — not random

Only 3 of 15 columns have gaps: `workclass` (5.8 %), `occupation` (5.8 %), `native_country`
(1.7 %).

| Column | Missing | Positive rate when **missing** | when **present** |
| --- | --- | --- | --- |
| `workclass` | 1 983 | 0.097 | 0.248 |
| `occupation` | 1 988 | 0.097 | 0.248 |
| `native_country` | 596 | 0.260 | 0.239 |

All 1 983 rows missing `workclass` are **also** missing `occupation` (100 % overlap), so these
are not two independent data-quality defects but one latent state — people outside the labour
force. And that state is strongly predictive: the positive rate drops from 24.8 % to 9.7 %.

> **Decision.** `workclass`, `occupation` and `native_country` are the only columns declared
> `nullable=True` in the data contract. The pipeline uses the standard
> `SimpleImputer(strategy="most_frequent")` for categoricals.
>
> ⚠️ **Flagged trade-off.** Most-frequent imputation replaces a meaningful "not in the labour
> force" signal with `Private`/`Prof-specialty`, destroying it. Encoding missingness as its own
> category is the single highest-value modelling improvement available and is listed first in
> the README's next steps.
> *Encoded in:* `src/income_mlops/data/schema.py`, `features.categorical`.

---

## 3. `age` and `hours_per_week` are non-monotonic — this is why the model is a tree

Positive rate by bracket:

| Age | 17-25 | 26-35 | 36-45 | 46-55 | 56-65 | 66-90 |
| --- | --- | --- | --- | --- | --- | --- |
| P(>50K) | 0.019 | 0.184 | 0.346 | **0.392** | 0.314 | 0.205 |

| Hours/week | 1-20 | 21-35 | 36-40 | 41-50 | 51-60 | 61-99 |
| --- | --- | --- | --- | --- | --- | --- |
| P(>50K) | 0.075 | 0.096 | 0.211 | 0.392 | **0.424** | 0.347 |

Both relationships are inverted U-shapes: income peaks in middle age and at ~50-60 hours, then
declines (retirement, and self-employed low earners working very long hours). Linear logistic
regression cannot represent that without manual binning or splines; a gradient-boosted tree
learns it from the data. By contrast, `education_num` **is** monotonic (0.016 at level 1 to
0.729 at level 16), which is why a linear baseline still performs respectably.

> **Decision.** LightGBM is the main model, logistic regression the baseline. This finding is
> also the *prediction* the Phase 5 quality gate tests: if the tree cannot beat the linear model
> on PR-AUC, the extra complexity is not justified and the build fails.
> *Encoded in:* `docs/decisions.md` (ADR), `evaluation.pr_auc_margin`.

---

## 4. `fnlwgt` is a survey artefact, not a person attribute — exclude it

`fnlwgt` is the census **sampling weight**: roughly how many people in the US population each
row represents. Its correlation with the target is **-0.0094**, and the class-conditional
distributions are visually indistinguishable (mean 190 202 for `<=50K` vs 187 883 for `>50K`).

The decisive argument is semantic, not statistical: the column describes the *survey design*,
not the customer. It would not exist for a real prospect at prediction time, so a model that
leaned on it could not be deployed.

> **Decision. Exclude `fnlwgt`.** *Encoded in:* `features.excluded`.

---

## 5. `education` and `education_num` are the same variable twice — keep the ordinal one

The mapping is exactly **one-to-one**: 16 education levels, 16 distinct
`(education, education_num)` pairs, and zero levels mapping to more than one number. This is
redundancy by construction, not correlation.

Keeping both would double the weight of educational attainment in any distance- or
regularisation-based model and add 16 one-hot columns carrying no new information.

> **Decision. Keep `education_num`, exclude `education`.** The ordinal column preserves the
> natural Preschool → Doctorate ordering in a single feature, and the target relationship is
> monotonic in it. *Encoded in:* `features.numeric`, `features.excluded`.

---

## 6. `native_country` has a 39-category tail that must be folded, not one-hot encoded

91.4 % of rows are `United-States`. **39 of 41 categories hold under 1 % of the data each**,
together covering just 2 254 rows (6.6 %). One-hot encoding all of them would add ~40 columns
that are zero over 99 % of the time — ideal conditions for overfitting on a handful of rows.

The signal that does exist is coarse: 24.4 % positive rate for US-born vs 18.4 % for the rest.

> **Decision.** Keep the column, but encode it with **`min_frequency = 0.01`** so rare
> categories collapse into a single `infrequent` level, plus `handle_unknown="ignore"` so a
> country never seen during training cannot crash the API at serving time.
> *Encoded in:* `features.min_frequency`, and the Phase 3 `OneHotEncoder`.

---

## 7. `capital_gain` and `capital_loss` are sparse but carry a 3× lift — keep them raw

| Column | Zeros | Mean when non-zero | P(>50K) if zero | if non-zero |
| --- | --- | --- | --- | --- |
| `capital_gain` | 91.9 % | 12 668 | 0.206 | **0.618** |
| `capital_loss` | 95.2 % | 1 876 | 0.226 | **0.506** |

Both are extremely skewed (`capital_gain` is top-coded at 99 999) and over 90 % zero, yet a
non-zero value nearly triples the positive rate. Sparsity is not a reason to drop a feature when
the non-zero cases are this informative.

> **Decision.** Keep both as numeric features, **without** a log transform: tree models are
> invariant to monotonic transformations, so the transform would only complicate the pipeline
> and the API contract. *Encoded in:* `features.numeric`.

---

## 8. Excluding `sex` and `race` does not make the model blind to them

Base rates differ sharply across both attributes:

| `sex` | n | P(>50K) | | `race` | n | P(>50K) |
| --- | --- | --- | --- | --- | --- | --- |
| Male | 22 823 | **0.304** | | Asian-Pac-Islander | 1 057 | 0.271 |
| Female | 11 365 | **0.108** | | White | 29 255 | 0.254 |
| | | | | Other | 275 | 0.131 |
| | | | | Black | 3 272 | 0.118 |
| | | | | Amer-Indian-Eskimo | 329 | 0.106 |

Critically, **`relationship` is a near-perfect proxy for `sex`**: `Husband` is 100 % male and
`Wife` is 99.9 % female. Removing the `sex` column removes the *label*, not the *information*.
Dropping `relationship` too would cost real signal (45-46 % positive rate for Husband/Wife
against 1.5 % for Own-child) and still leave `marital_status` as a weaker proxy.

> **Decision.** Exclude `sex` and `race` as model inputs for a **normative** reason — targeting
> a commercial offer by sex or race is not defensible however predictive it is — while keeping
> both columns in the dataset for the fairness analysis.
>
> This project therefore makes **no claim of fairness by omission**. Phase 5 reports precision,
> recall and predicted-positive rate per `sex`, `race` and age group, with the maximum gap
> between groups, because measuring the outcome is the only honest way to state it.
> *Encoded in:* `features.excluded`, `features.sensitive`, and the Phase 5 segment report.

---

## Resulting feature set

**10 model features** — 5 numeric + 5 categorical:

| Role | Columns |
| --- | --- |
| Numeric | `age`, `education_num`, `hours_per_week`, `capital_gain`, `capital_loss` |
| Categorical | `workclass`, `marital_status`, `occupation`, `relationship`, `native_country` |
| Excluded | `fnlwgt` (survey weight), `education` (redundant), `sex`, `race` (normative) |
| Sensitive (reporting only) | `sex`, `race`, plus derived age groups |

`tests/unit/test_features_config.py` asserts that these lists partition the dataset exactly:
every column in the pandera contract is either a model feature, explicitly excluded, or the
target — so a new upstream column cannot be silently ignored.
