# Design

## Problem

A team ran a campaign and has a table with a treatment flag, an outcome and some covariates. They need three answers: what did it change on average, for whom, and is it worth paying for again. Each answer has a plausible wrong version. A wrong estimator still prints a number with a narrow interval, and nothing in the data reveals the mistake, because no row shows both outcomes.

causalkit therefore treats known-truth data as a normal input. Every estimator and learner runs on the simulator through the same code path as on a real file, and the report adds bias and coverage when the truth is there.

## Goals

- One config leads from a file to an effect, an uplift ranking, a priced policy and a sensitivity check.
- Every stage is replaceable by name, from the kit or from a project's own module.
- Everything runs on a laptop CPU, offline, on scikit-learn.
- Warnings appear next to the numbers they affect.

## Non-goals

- Causal discovery, or deciding from a graph which covariates to adjust for. The analyst names them.
- Instruments, difference-in-differences, synthetic control, continuous or multi-valued treatments.
- Serving models. The output is a report, not an API.

## Architecture

```mermaid
flowchart TB
  CFG[config.py<br/>YAML to AnalysisConfig] --> PIPE[pipeline.py<br/>runs the chosen sections]
  PIPE --> LOAD[data/<br/>dataset, then validate]
  LOAD --> CD[(CausalData<br/>frame + schema)]
  CD --> EXP[experiment.py]
  CD --> NUI[nuisance.py<br/>cross-fitted predictions]
  MOD[models.py<br/>propensity and outcome models] --> NUI
  NUI --> OVL[overlap.py]
  NUI --> ATE[ate.py]
  NUI --> CATE[cate.py]
  ATE --> SENS[sensitivity.py]
  CATE --> RANK[(Ranking<br/>score, y, t, weights)]
  RANK --> MET[metrics.py]
  RANK --> POL[policy.py]
  PIPE --> REP[report.py]
  ATE --> COV[coverage.py<br/>repeats over seeds]
```

Three objects carry the data:

| Object | Holds | Guarantee |
|---|---|---|
| `CausalData` | Validated frame and schema | Treatment is 0/1 with two arms, the outcome is complete, each column has one role, undeclared columns are gone |
| `Nuisances` | Propensity and outcome predictions for one dataset | Every prediction comes from models that did not see that row; each is computed once, on first use |
| `Ranking` | Predicted effects beside held-out outcomes | Metrics and policies read only this, so they work for any learner |

## Data flow

1. `load_config` merges `extends`, applies `-o` overrides and imports `plugins`.
2. The dataset stage returns a frame. `validate` checks it against the schema and lists all problems in one error.
3. `experiment` reads the validated rows directly.
4. `estimate` and `sensitivity` build one `Nuisances` on all rows. Every estimator reads from it.
5. `uplift` splits the rows, stratified by arm and by a binary outcome. Learners fit on the training part. Metrics and policies see only the other part.
6. `write_run` stores `report.md`, `metrics.json` and the resolved `config.yaml`. That config reproduces the run.

## Stages and their interfaces

The contracts are `typing.Protocol` classes in [core/stages.py](../src/causalkit/core/stages.py).

| Stage | Contract |
|---|---|
| `dataset` | `load() -> DataFrame` |
| `experiment` | `analyse(data) -> dict` |
| `propensity` | `fit(frame, t)`, `predict(frame) -> array` |
| `outcome` | `fit(x, y)`, `predict(x) -> array` |
| `ate` | `estimate(nuisances) -> Effect` |
| `cate` | `fit(nuisances)`, `predict(x) -> array` |
| `metric` | `metric(ranking) -> float or None` |
| `policy` | `choose(effects, costs) -> chance of treatment per row` |
| `sensitivity` | `assess(data, effects) -> dict` |

A factory registers under a name with a Pydantic params model, so a typo in a config fails before any fitting starts.

## Methods

With treatment `t`, outcome `y`, propensity `e(x)` and outcome models `m0(x)`, `m1(x)`:

| Name | Formula | Right when |
|---|---|---|
| `naive` | mean of treated minus mean of control | Treatment was randomised |
| `regression` | One linear model per arm on centred covariates; difference of the intercepts, HC1 variance plus the spread of the row effects | No hidden confounder, linear outcome |
| `ipw` | Difference of means weighted by `1/e` and `1/(1-e)`, weights normalised per arm | No hidden confounder, right propensity model |
| `aipw` | Mean of `m1 - m0 + t(y - m1)/e - (1-t)(y - m0)/(1-e)` | No hidden confounder, and either model is right |

The learners follow [Künzel et al. 2019](https://arxiv.org/abs/1706.03461) (S, T, X) and [Kennedy 2023](https://arxiv.org/abs/2004.14497) (DR).

Ranking metrics sort the held-out rows by predicted effect. For the top `k` rows, let `N_t`, `N_c` be the arm sizes and `Y_t`, `Y_c` the outcome sums:

- Qini curve: `(Y_t - Y_c * N_t / N_c) / N`. `qini` is the area between this curve and the straight line to its end point.
- `qini_normalized`: that area divided by the area of a perfect ranking. This is [scikit-uplift's definition](https://www.uplift-modeling.com/en/latest/api/metrics/qini_auc_score.html), and a test compares the two.
- Cumulative gain curve: `(Y_t / N_t - Y_c / N_c) * k / N`. `auuc` is the area under it. Random targeting scores half the average effect.

Tied scores enter the curve together, so a constant prediction gets a Qini of exactly 0. With `weighting: ipw`, counts and sums use inverse propensity weights scaled to the arm sizes.

Sensitivity uses the E-value of [VanderWeele and Ding 2017](https://doi.org/10.7326/M16-2607), with their conversion `exp(0.91 d)` for continuous outcomes, and the robustness value and benchmark bounds of [Cinelli and Hazlett 2020](https://doi.org/10.1111/rssb.12348).

## Key decisions

| Decision | Record |
|---|---|
| Own estimators on scikit-learn, no EconML or DoWhy in the core | [0001](decisions/0001-own-estimators-on-scikit-learn.md) |
| One shared set of cross-fitted predictions | [0002](decisions/0002-share-cross-fitted-nuisances.md) |
| The truth is the mean effect of the rows at hand | [0003](decisions/0003-truth-is-the-mean-row-effect.md) |
| Semi-synthetic data simulates treatment and outcome | [0004](decisions/0004-simulate-outcomes-in-semi-synthetic-data.md) |
| The default Qini is an area in outcomes per row | [0005](decisions/0005-unnormalised-qini-by-default.md) |
| IPW intervals treat propensities as known | [0006](decisions/0006-conservative-ipw-intervals.md) |
| Profit comes from outcomes, and no winner is picked | [0007](decisions/0007-measure-profit-on-outcomes.md) |
| The Hillstrom loader is in the kit, pinned by hash | [0008](decisions/0008-pin-hillstrom-by-hash.md) |

## Failure modes

| What goes wrong | What the kit does |
|---|---|
| Broken randomisation or logging | Chi-square test on the arm sizes at p < 0.001; the warning comes before the result |
| Arms that hardly overlap | Propensity histogram, share of clipped rows and effective sample size per arm |
| Uplift metrics on confounded rows | Balance check on the held-out rows, for differences above 0.1 SD that chance does not explain; the report names the covariates and the setting that fixes it |
| Outcome model of the wrong shape | `aipw` stays close to the truth, and `causalkit coverage` shows the damage to `regression` |
| Hidden confounder | Cannot be detected. The sensitivity section says how strong it must be |
| Covariate changed by the treatment | Cannot be detected. The README warns about it |
| Outcome or true effect used as a covariate | Rejected: a column has one role |
| Fewer rows in an arm than folds | Error naming both numbers |
| A chosen group without both arms | Profit is `n/a`, not zero |
| Control mean close to zero | Relative lift is left out |
| Changed or intercepted download | Refused: the hash differs |

## Testing

- Statistical tests: over 50 seeds, each consistent estimator's 95% interval must hold the truth at least 90% of the time, both in an experiment and under confounding. `aipw` must survive a wrong outcome model and a wrong propensity model.
- Reference values: Welch against SciPy, the normalised Qini against scikit-uplift, E-values and robustness values against the numbers published with the methods.
- Hand-computed examples for the Qini curve, the gain curve and policy profit.
- Behaviour through public entry points: a config produces every section, the stored config reproduces the run, a plugin works, and user mistakes end in one line.

CI runs lint, the tests and `make demo`, without network access to any dataset.

## At a larger scale

- **Rows.** Everything is in memory. Beyond a few million rows, sample for the learners and compute the averages in the warehouse, since `contrast` needs only sums per arm.
- **Dependence.** Customers with several rows need clustered errors, and folds that keep a customer together. Neither exists yet.
- **Decisions over time.** A policy changes who is treated. Keep a random holdout in every campaign so the next round can still be measured.
- **Many tests.** The kit reads one experiment. A platform needs corrections for repeated looks and for many metrics.
