# 0003. The truth is the mean effect of the rows at hand

Status: accepted, 2026-12-22

## Context

A simulated dataset has two candidate truths: the population effect set in the config, and the mean of `true_effect` over the sampled rows. For binary outcomes, probabilities are clipped to [0, 1], so the configured effect is not exactly what the rows got.

## Decision

Bias and coverage compare with the mean of `true_effect`. It exists for every simulated and semi-synthetic dataset and is right after clipping.

## Consequences

- One definition works for all data with a known truth.
- The intervals of `regression` and `aipw` also allow for sampling the rows from a population. Against this truth they cover slightly more than 95%.
