# 0006. IPW intervals treat propensities as known

Status: accepted, 2026-12-22

## Context

Estimating the propensities usually makes IPW more precise than knowing them. An exact correction depends on the propensity model, and boosting has no simple one.

## Decision

The default interval treats the weights as fixed. `ci: bootstrap` refits every model on each resample.

## Consequences

- Default intervals work with any propensity model, and err on the wide side: 100% coverage over 100 seeds on `configs/sim-observational.yaml`, against a nominal 95%.
- `aipw` gives the narrower interval on the same data and is the better default.
