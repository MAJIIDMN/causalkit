# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-22

First release.

### Added

- One YAML config per analysis, with a registry per stage, `extends:`, `-o key.path=value`
  overrides and `plugins:` for project stages.
- Datasets: CSV or Parquet with a choice of two arms, a simulator with a known effect per row, a
  semi-synthetic mode that adds confounding to a real experiment, and the Hillstrom email
  experiment, downloaded once and checked against a pinned hash.
- `causalkit experiment`: difference in means with a Welch interval, relative lift, sample ratio
  check and detectable effect. `causalkit power` gives sample sizes for rates and means.
- `causalkit estimate`: naive, regression, IPW and doubly robust estimates of the average effect,
  with cross-fitted models, influence-function or bootstrap intervals, propensity overlap,
  effective sample size and covariate balance.
- `causalkit uplift`: S-, T-, X- and DR-learners against a random baseline, scored on held-out rows
  with Qini, normalised Qini, AUUC, uplift at k and PEHE, each with a bootstrap interval. Optional
  inverse propensity weights for observational data.
- Targeting policies priced by a cost model: incremental profit, its interval and ROI for top-k and
  profit rules against contacting everybody, nobody or a random share.
- `causalkit sensitivity`: E-values, robustness values, a partial R2 grid and observed covariates as
  benchmarks.
- `causalkit coverage`: bias, RMSE and interval coverage per estimator over many simulated datasets.
- `causalkit run` writes every section to one Markdown report with `metrics.json` and the resolved
  config.

[Unreleased]: https://github.com/MAJIIDMN/causalkit/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/MAJIIDMN/causalkit/releases/tag/v0.1.0
