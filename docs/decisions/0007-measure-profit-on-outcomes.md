# 0007. Profit comes from outcomes, and no winner is picked

Status: accepted, 2026-12-22

## Context

The profit of a policy can be summed from predicted effects, or measured by comparing treated and control outcomes among the chosen rows. Reports also tempt the reader to take the best learner and quote its profit.

## Decision

Profit is measured on held-out outcomes, with an interval. The table lists every learner and rule. The kit does not choose one, and the report says that the best row is an optimistic estimate.

## Consequences

- A model with inflated predictions cannot inflate its own profit.
- Intervals are wide on small held-out sets, which is honest.
- Choosing and confirming a policy takes a second dataset or campaign.
