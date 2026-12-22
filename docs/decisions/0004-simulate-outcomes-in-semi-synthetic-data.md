# 0004. Semi-synthetic data simulates treatment and outcome

Status: accepted, 2026-12-22

## Context

Selection bias can be added to a real experiment in two ways:

1. Drop rows with a chance that depends on covariates. Outcomes stay real, but the true effect is only known through the experiment's own noisy estimate.
2. Keep the covariates, then simulate treatment and outcome. The effect of every row is known exactly.

## Decision

Use option 2. The outcome without treatment is learned from the experiment's control arm, so its level and its link to the covariates stay realistic. Treatment favours rows with a high predicted outcome, as when a campaign goes to the best customers. `confounders` can limit both to named columns, which makes the causal graph explicit.

## Consequences

- Bias, coverage and PEHE can be computed exactly.
- The untreated outcome follows a linear or logistic model, which flatters linear estimators.
- Option 1 is on the roadmap as a complement.
