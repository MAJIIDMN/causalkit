# 0002. Share one set of cross-fitted predictions

Status: accepted, 2026-12-22

## Context

IPW, AIPW, the DR-learner and the overlap report all need propensities, and some need outcome predictions. Each could fit its own.

## Decision

`Nuisances` holds the models and folds for one dataset and computes each prediction once, on first use. All estimators receive the same object. Propensities are cross-fitted for IPW as well.

## Consequences

- Differences between estimators come from the method, not from different folds.
- The overlap report describes the weights that were really used.
- A bootstrap has to refit through `Nuisances.on(data)`, which is slow and therefore optional.
- `regression` stays outside: it fits its own linear models, because its interval depends on their form.
