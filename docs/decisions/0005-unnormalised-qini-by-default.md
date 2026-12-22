# 0005. The default Qini is an area in outcomes per row

Status: accepted, 2026-12-22

## Context

Libraries disagree on the Qini coefficient. scikit-uplift divides the area by that of a perfect ranking, which is defined only for 0/1 outcomes. The perfect ranking also uses each row's outcome, so the ratio is small even for good models.

## Decision

`qini` is the plain area between the curve and random targeting, per row of the sample. `qini_normalized` is scikit-uplift's version. It returns nothing for continuous outcomes or weighted rows.

## Consequences

- One metric works for revenue, for conversion and for weighted data, and 0 always means random.
- `qini` values are not comparable between datasets with different outcome scales.
- Results can still be compared with published scikit-uplift numbers through the second metric.
