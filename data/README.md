# Data

Nothing in this folder is committed except this file.

## Simulated data

`dataset: {impl: simulator}` creates rows in memory from a seed. To look at them as a file:

```bash
uv run causalkit data simulate -c configs/sim-observational.yaml --out data/sim.csv
```

| Column | Role | Notes |
|---|---|---|
| `x1`, `x2` | covariates | Raise the outcome, and the chance of treatment when `confounding` is above 0 |
| `x3`, `segment` | covariates | `x3`, `x1` and `segment = c` change the effect when `heterogeneity` is above 0 |
| `x4`, `x5` | covariates | Noise |
| `treatment` | 0/1 | |
| `outcome` | 0/1 or continuous | |
| `true_propensity` | known propensity | Use it with `propensity: known` |
| `true_effect` | true effect of each row | Never shown to a model |

The generator is [src/causalkit/data/simulate.py](../src/causalkit/data/simulate.py), MIT like the rest of the code.

## Hillstrom email experiment (2008)

64,000 customers, randomly sent a men's email, a women's email or none. Columns: `recency`, `history_segment`, `history`, `mens`, `womens`, `zip_code`, `newbie`, `channel`, `segment` (the arm), `visit`, `conversion`, `spend`.

```bash
uv run causalkit data hillstrom    # writes data/hillstrom.csv, 4 MB
```

- Source: Kevin Hillstrom, MineThatData E-Mail Analytics and Data Mining Challenge, 2008-03-20, `http://www.minethatdata.com/`. Accessed 2026-12-22.
- Fallback: the copy that scikit-uplift's `fetch_hillstrom` downloads.
- The primary host serves plain http, so both downloads are checked against a SHA-256 pinned in [loaders.py](../src/causalkit/data/loaders.py).
- Terms: the download carries no license file. It was published for a public analysis challenge. Check with the author before redistributing it.

`dataset: {impl: hillstrom, arm: womens}` compares one email arm (`mens`, `womens`, or `any`) with no email. All columns in the file are measured before the email except `visit`, `conversion` and `spend`.

## Criteo Uplift v2

13.9 million rows of an advertising experiment. It is not supported here: pandas would need far more memory than the 2 vCPU machine this kit is tested on has. Take a sample to a CSV and use `dataset: {impl: csv}`. See the [Criteo AI Lab dataset page](https://ailab.criteo.com/criteo-uplift-prediction-dataset/) for the download and its license.
