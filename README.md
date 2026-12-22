# causalkit

Treatment effects, uplift models and targeting policies, checked against data with a known truth.

[![ci](https://github.com/MAJIIDMN/causalkit/actions/workflows/ci.yml/badge.svg)](https://github.com/MAJIIDMN/causalkit/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

[Results](#results) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Usage](#usage) · [Use it in a project](#use-it-in-a-project) · [Configuration](#configuration) · [Limitations](#limitations) · [Roadmap](#roadmap)

This is `make coverage SEEDS=100`: four estimators on 100 simulated datasets of 10,000 rows, where two covariates raise both the chance of treatment and the outcome. The true effect is 0.5.

```text
| estimator | bias | RMSE | mean interval width | coverage |
| --- | --- | --- | --- | --- |
| naive | 0.9652 | 0.9657 | 0.1367 | 0.0% |
| regression | -0.0589 | 0.0648 | 0.1118 | 44.0% |
| ipw | -0.0047 | 0.0317 | 0.1762 | 100.0% |
| aipw | -0.0043 | 0.0326 | 0.1376 | 98.0% |
```

The plain difference in means nearly triples the effect. Linear regression removes most of that bias, but the outcome is slightly curved, so its 95% interval holds the truth in only 44 of 100 datasets. On real data you would never see that. Here you can, because the truth is simulated.

## Why

"Did the promotion work, and who should get it next time?" often gets a treated-minus-control difference on observational data, an uplift model judged by accuracy, and no word on what a hidden confounder could do. causalkit makes the checks part of the run:

- Every estimator reports an interval, and one command tests that interval against known effects.
- An experiment whose arm sizes do not fit the plan gets a warning ahead of its result.
- Uplift models are ranked and priced on held-out rows, using the outcomes of both arms.
- A sensitivity section says how strong a hidden confounder must be to change the answer.

Use [EconML](https://github.com/py-why/EconML) or [DoWhy](https://github.com/py-why/dowhy) instead if you need instrumental variables, causal forests or automatic identification from a graph. causalkit covers one binary treatment, and its models need only scikit-learn.

## Quick start

You need Python 3.11 or newer, [uv](https://docs.astral.sh/uv/) and `make`.

```bash
git clone https://github.com/MAJIIDMN/causalkit.git
cd causalkit
make setup
make demo
```

`make demo` runs three simulated analyses offline (14 seconds on 2 vCPUs) and writes their reports to `runs/`. The first one ends like this:

```text
| measure | value | 95% interval |
| --- | --- | --- |
| treated mean | 0.1669 |  |
| control mean | 0.1491 |  |
| difference | 0.0178 | 0.0077 to 0.0279 |
| relative lift | 11.9% | 4.8% to 19.1% |
```

## Results

### Who to target, on simulated data

From `make demo`, with [configs/uplift.yaml](configs/uplift.yaml): 10,000 training rows and 10,000 held-out rows. A contact costs 1 and a conversion is worth 25. The effect averages 3.2 percentage points and is negative for some customers. "True profit" uses the simulated effects, which the models never see.

| Policy | Contacted | Measured profit | 95% interval | True profit |
|---|---|---|---|---|
| Everybody | 100.0% | -2,798 | -7,033 to 1,437 | -1,875 |
| Random 30% | 30.0% | -839 | -2,110 to 431 | -563 |
| Top 30%, S-learner | 30.0% | 4,617 | 2,100 to 7,134 | 5,535 |
| Top 30%, T-learner | 30.0% | 3,492 | 961 to 6,023 | 5,062 |
| Top 30%, X-learner | 30.0% | 3,732 | 1,201 to 6,262 | 5,589 |
| Top 30%, DR-learner | 30.0% | 3,697 | 1,179 to 6,215 | 4,887 |

The intervals overlap, so this run does not say which learner is best. It does say that targeting beats contacting everybody.

### Uplift models on a real experiment

From `uv run causalkit run -c configs/hillstrom.yaml`: Hillstrom's 2008 email experiment, women's email against no email, outcome = visited the site. 42,693 customers, half of them held out.

The email raised the visit rate from 10.6% to 15.1%, a difference of 4.5 points (95% interval 3.9 to 5.2).

| Learner | Qini (0 = random) | Normalised Qini | Effect in the top 30% |
|---|---|---|---|
| Random | 0.0001 (-0.0012 to 0.0015) | 0.0023 | 0.0514 |
| S | 0.0033 (0.0019 to 0.0045) | 0.0540 | 0.0619 |
| T | 0.0032 (0.0019 to 0.0046) | 0.0537 | 0.0727 |
| X | 0.0036 (0.0023 to 0.0050) | 0.0605 | 0.0745 |
| DR | 0.0033 (0.0020 to 0.0045) | 0.0545 | 0.0696 |

All four learners rank better than random, and none stands out.

## How it works

```mermaid
flowchart LR
  D[dataset<br/>csv, simulator,<br/>semi_synthetic, hillstrom] --> V[schema check]
  V --> E[experiment<br/>difference, SRM, power]
  V --> N[nuisance models<br/>propensity + outcome,<br/>cross-fitted]
  N --> O[overlap and balance]
  N --> A[ate<br/>naive, regression, ipw, aipw]
  A --> S[sensitivity<br/>E-value, robustness value]
  V --> H[train / held-out split]
  H -->|train| C[cate<br/>s, t, x, dr]
  C --> M[metric<br/>qini, auuc, uplift_at_k, pehe]
  H -->|held-out| M
  M --> P[policy<br/>top_k, profit]
  E --> R[report.md + metrics.json]
  O --> R
  A --> R
  S --> R
  M --> R
  P --> R
```

| Stage | Built-in implementations | What it does |
|---|---|---|
| `dataset` | `csv`, `simulator`, `semi_synthetic`, `hillstrom` | Loads rows. `semi_synthetic` keeps the covariates of a real experiment and adds confounded treatment with a known effect |
| `experiment` | `diff_in_means` | Welch interval, relative lift, sample ratio check, detectable effect |
| `propensity` | `logistic`, `hgb`, `constant`, `known` | Chance of treatment per row |
| `outcome` | `linear`, `hgb` | Expected outcome per row, used by `aipw` and the learners |
| `ate` | `naive`, `regression`, `ipw`, `aipw` | Average effect with a 95% interval |
| `cate` | `random`, `s`, `t`, `x`, `dr` | Effect per row |
| `metric` | `qini`, `qini_normalized`, `auuc`, `uplift_at_k`, `pehe` | Quality of the ranking on held-out rows |
| `policy` | `treat_none`, `treat_all`, `random`, `top_k`, `profit` | Who to contact, and what that earns |
| `sensitivity` | `e_value`, `omitted_variable` | Strength a hidden confounder needs |

`uv run causalkit stages` prints this list with one line per implementation. [docs/DESIGN.md](docs/DESIGN.md) explains the interfaces, the failure modes and the metric formulas.

## Usage

### Compare estimators on observational data

```bash
uv run causalkit estimate -c configs/sim-observational.yaml
```

```text
| estimator | effect | 95% interval | std. error | bias | covers truth |
| --- | --- | --- | --- | --- | --- |
| naive | 1.4647 | 1.3969 to 1.5325 | 0.0346 | 0.9630 | no |
| regression | 0.4604 | 0.4043 to 0.5165 | 0.0286 | -0.0413 | yes |
| ipw | 0.4982 | 0.4107 to 0.5857 | 0.0446 | -0.0036 | yes |
| aipw | 0.5065 | 0.4393 to 0.5736 | 0.0343 | 0.0048 | yes |
```

The report also has the propensity histogram per arm, the effective sample size after weighting, and the balance of each covariate before and after it. The last two columns appear only when the schema names a `true_effect`.

### Ask how fragile the answer is

```bash
uv run causalkit sensitivity -c configs/sim-observational.yaml
```

```text
E-value of `aipw`: 2.04, and 1.92 for the interval's end nearest to no effect.
Linear regression estimate 0.6175. Robustness value 20.9%
```

Below these lines (shortened here) the report compares a hidden confounder with your own covariates, for example "as strong as x2".

### Plan an experiment

```bash
uv run causalkit power --baseline 0.10 --effect 0.02
```

```text
treated 3839, control 3839, total 7678
```

Use `--sd` instead of `--baseline` for a continuous outcome.

### Check intervals before trusting them

```bash
make coverage CONFIG=configs/sim-observational.yaml SEEDS=100
```

Change the simulator until it resembles your problem (treated share, confounding, curvature), then see which estimators still cover the truth.

## Use it in a project

Install the tagged version:

```bash
uv add "causalkit @ git+https://github.com/MAJIIDMN/causalkit@v0.1.0"
```

Point a config at your file and give each column one role:

```yaml
name: spring-promo
dataset:
  impl: csv
  path: data/promo.csv
  arms: {column: group, treated: email, control: none}
schema:
  treatment: treatment
  outcome: converted
  numeric: [age, past_orders]
  categorical: [region]
nuisance:
  propensity: logistic
  outcome: {impl: hgb, min_samples_leaf: 200}
policy:
  costs: {cost_per_contact: 0.5, value_per_outcome: 30}
```

Drop `arms` if the file already has a 0/1 treatment column. Then `uv run causalkit run -c promo.yaml` writes every section to `runs/spring-promo/run/report.md`.

> [!IMPORTANT]
> List only covariates measured before the treatment. A column the treatment can change, such as visits after the email, hides part of the effect, and no check in causalkit can detect it.

To add your own implementation, register it in a module and list that module under `plugins:`. This is [tests/plugin_example.py](tests/plugin_example.py), which the test suite runs:

```python
import numpy as np

from causalkit.core.effects import Effect, contrast
from causalkit.core.registry import ATE


class TrimmedIpw:
    def estimate(self, nuisances) -> Effect:
        data, e = nuisances.data, nuisances.raw_propensity
        kept = np.flatnonzero((e > 0.1) & (e < 0.9))
        return contrast(data.y[kept], data.t[kept], nuisances.weights[kept])


@ATE.register("trimmed_ipw")
def trimmed_ipw(params):
    """IPW on rows with a propensity between 0.1 and 0.9 (Crump et al. 2009)."""
    return TrimmedIpw()
```

```yaml
plugins: [myproject.estimators]
ate: [naive, aipw, trimmed_ipw]
```

The stage contracts are in [src/causalkit/core/stages.py](src/causalkit/core/stages.py).

## Configuration

A config is one YAML file. Unknown keys and unknown params are rejected.

| Key | Default | Meaning |
|---|---|---|
| `name` | required | Also the run folder |
| `dataset`, `schema` | required | Where the rows come from, and each column's role |
| `seed` | 0 | Folds, split, learners and bootstrap; the simulator has its own `dataset.seed` |
| `experiment` | `diff_in_means` | `treated_share` is the planned split |
| `nuisance` | `logistic`, `linear` | `propensity`, `outcome`, `folds` (5) and `clip` (0.01) |
| `ate` | all four | Add `{impl: aipw, ci: bootstrap}` for a bootstrap interval |
| `uplift` | all learners | `test_size` (0.5), `learners`, `metrics`, `bootstrap` (200), and `weighting: ipw` for observational data |
| `policy` | none | `costs` and `rules`; without it the report has no policy section |
| `sensitivity` | both | |
| `plugins`, `output_dir`, `extends` | | Extra modules, parent folder of the runs, parent config |

Override any key from the shell: `-o dataset.n=5000 -o nuisance.propensity=hgb`.

## Data

The demo data is simulated in memory with a fixed seed. Hillstrom's file is downloaded once to `data/`, checked against a pinned SHA-256, and never committed. [data/README.md](data/README.md) lists sources and columns.

## Limitations

- One binary treatment and one outcome at a time. For a multi-arm test, run each arm against control.
- `regression`, `ipw`, `aipw` and the learners assume that every confounder is in the schema. The sensitivity section measures how much that matters, and cannot rule a confounder out.
- Reports compare learners and policies on held-out rows. There is no command yet that scores new customers.
- `ipw` intervals are too wide (100% coverage above), because they treat estimated propensities as known.
- `omitted_variable` describes a linear regression with one common effect. Its estimate can differ from `aipw`.
- Intervals for uplift metrics and profit cover the luck of the held-out rows, not of the training rows.
- Rows are treated as independent. Repeated rows per customer, or customers who influence each other, make every interval too narrow.
- `plugins:` imports Python modules, so run only configs you trust.
- The simulated results test the code. They say nothing about your campaign.

## Development

```bash
make lint test    # ruff and pytest
make hooks        # pre-commit hooks
```

[docs/decisions/](docs/decisions/) records why the kit works the way it does, and [CHANGELOG.md](CHANGELOG.md) lists what changed. Report bugs in [GitHub issues](https://github.com/MAJIIDMN/causalkit/issues).

## Roadmap

- [x] Simulator, semi-synthetic data, experiment analysis, four ATE estimators, four meta-learners, uplift metrics, policies, sensitivity
- [ ] Save a fitted learner and score new rows with it
- [ ] CUPED variance reduction for experiments
- [ ] Adapters for DoWhy, EconML and CausalML behind extras
- [ ] Qini and overlap plots behind a `plots` extra
- [ ] Biased resampling of a real experiment, keeping its real outcomes

## License

[MIT](LICENSE). Hillstrom's data has its own terms, see [data/README.md](data/README.md).
