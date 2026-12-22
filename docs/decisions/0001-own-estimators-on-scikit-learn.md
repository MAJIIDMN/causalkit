# 0001. Own estimators on scikit-learn

Status: accepted, 2026-12-22

## Context

EconML, CausalML and DoWhy implement most of what the kit needs. They also bring many dependencies, and the target machine has 836 MiB of memory.

## Decision

Implement the four ATE estimators and four meta-learners on NumPy and scikit-learn. Other libraries can join later as adapters behind extras.

## Consequences

- The core installs with seven direct dependencies.
- Each estimator is short enough to read next to its formula.
- Correctness is our job. Coverage tests over seeds and published reference values carry it.
- Causal forests and instruments are out of reach until an adapter exists.
