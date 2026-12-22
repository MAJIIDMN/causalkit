"""Report stage: the results as Markdown, metrics.json and the resolved config."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from causalkit.config import AnalysisConfig
from causalkit.overlap import IMBALANCED


def table(header: list[str], rows: list[list[Any]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(_cell(v) for v in row) + " |" for row in lines) + "\n"


def _cell(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return _number(value)
    # A pipe in a column or arm name would break the table.
    return str(value).replace("|", "\\|")


def _number(value: float) -> str:
    size = abs(value)
    text = f"{value:,.0f}" if size >= 100 else f"{value:.{2 if size >= 10 else 4}f}"
    return "0" if float(text.replace(",", "")) == 0 else text


def _range(pair: list[float] | None) -> str:
    return f"{_number(pair[0])} to {_number(pair[1])}" if pair else "n/a"


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def render_report(mx: dict[str, Any]) -> str:
    d = mx["data"]
    parts = [f"# {mx['name']}\n"]
    if mx["description"]:
        parts.append(mx["description"].strip() + "\n")
    parts.append(
        f"{d['rows']:,} rows ({d['treated']:,} treated, {d['control']:,} control) from "
        f"`{d['dataset']}`. Outcome `{d['outcome']}` ({d['outcome_type']}), "
        f"{len(d['covariates'])} covariates, data hash `{d['hash']}`, seed {mx['seed']}, "
        f"{mx['seconds']} s.\n"
    )
    if d["true_ate"] is not None:
        parts.append(f"Simulated data: the true average effect is {_number(d['true_ate'])}.\n")
    renderers = [
        ("experiment", _experiment),
        ("ate", _ate),
        ("overlap", _overlap),
        ("uplift", _uplift),
        ("policy", _policy),
        ("sensitivity", _sensitivity),
    ]
    parts += [render(mx[key]) for key, render in renderers if key in mx]
    return "\n".join(parts)


def _experiment(ex: dict[str, Any]) -> str:
    srm, lift, mde = ex["srm"], ex["relative_lift"], ex["detectable_effect"]
    rows = [
        ["treated mean", ex["treated"]["mean"], ""],
        ["control mean", ex["control"]["mean"], ""],
        ["difference", ex["difference"], _range(ex["ci"])],
    ]
    if lift:
        rows.append(
            ["relative lift", _percent(lift["estimate"]), " to ".join(map(_percent, lift["ci"]))]
        )
    verdict = (
        "**The arm sizes do not match the plan. Find out why before using any result below.**"
        if srm["mismatch"]
        else "The arm sizes fit the plan."
    )
    return "\n".join(
        [
            "## Experiment\n",
            f"{verdict} Planned treated share {srm['planned_treated_share']:g}, "
            f"chi-square p = {srm['p_value']:.3g}.\n",
            table(["measure", "value", "95% interval"], rows),
            f"p = {ex['p_value']:.3g}. With these arm sizes, a true difference of "
            f"{_number(mde['difference'])} is found {mde['power']:.0%} of the time.\n",
        ]
    )


def _ate(rows: list[dict[str, Any]]) -> str:
    header = ["estimator", "effect", "95% interval", "std. error"]
    body = [[r["estimator"], r["estimate"], _range(r["ci"]), r["se"]] for r in rows]
    if "bias" in rows[0]:
        header += ["bias", "covers truth"]
        body = [[*cells, r["bias"], r["covers_truth"]] for cells, r in zip(body, rows, strict=True)]
    return "## Average effect\n\n" + table(header, body)


def _overlap(ov: dict[str, Any]) -> str:
    ess = [
        [arm, v["rows"], f"{v['effective']:,.0f}", _percent(v["effective"] / v["rows"])]
        for arm, v in ov["effective_sample_size"].items()
    ]
    histogram = [
        [f"{b['from']:.1f} to {b['to']:.1f}", b["control"], b["treated"]] for b in ov["histogram"]
    ]
    balance = [[b["covariate"], b["raw"], b["weighted"]] for b in ov["balance"]]
    return "\n".join(
        [
            "## Overlap and balance\n",
            f"{ov['clipped_share']:.1%} of propensities were outside [{ov['clip']:g}, "
            f"{1 - ov['clip']:g}] and clipped.\n",
            table(["propensity", "control", "treated"], histogram),
            table(["arm", "rows", "effective rows after weighting", "share"], ess),
            f"Standardised mean differences; above {IMBALANCED:g} in absolute value is worth a "
            "look.\n",
            table(["covariate", "raw", "weighted"], balance),
        ]
    )


def _uplift(up: dict[str, Any]) -> str:
    parts = [
        "## Uplift models\n",
        f"Fitted on {up['train_rows']:,} rows, measured on {up['test_rows']:,} held-out rows "
        f"(weighting: {up['weighting']}).\n",
    ]
    if up["imbalanced"]:
        fix = "Set `uplift.weighting: ipw`. " if up["weighting"] == "none" else ""
        parts.append(
            f"**The held-out arms differ on {', '.join(up['imbalanced'])}. {fix}Rankings and "
            "profits below may reflect who was treated, not what treatment did.**\n"
        )
    labels = list(up["learners"][0]["metrics"])
    rows = [
        [
            m["learner"],
            m["mean_predicted"],
            *[_with_range(m["metrics"][label]) for label in labels],
        ]
        for m in up["learners"]
    ]
    parts.append(table(["learner", "mean predicted effect", *labels], rows))
    parts.append("Observed effect per tenth of the ranking, best first:\n")
    header = ["top share", *[m["learner"] for m in up["learners"]]]
    gains = [
        [f"{group[0]['top_share']:.0%}", *[g["observed"] for g in group]]
        for group in zip(*[m["gain"] for m in up["learners"]], strict=True)
    ]
    parts.append(table(header, gains))
    return "\n".join(parts)


def _with_range(score: dict[str, Any]) -> str:
    if score["value"] is None:
        return "n/a"
    text = _number(score["value"])
    return f"{text} ({_range(score['ci'])})" if score["ci"] else text


def _policy(policy: dict[str, Any]) -> str:
    costs, rows = policy["costs"], policy["rows"]
    header = [
        "policy",
        "learner",
        "contacted",
        "effect per contact",
        "profit",
        "95% interval",
        "ROI",
    ]
    simulated = any("true_profit" in r for r in rows)
    body = []
    for r in rows:
        cells = [
            r["policy"],
            r["learner"] or "",
            _percent(r["share"]),
            r["effect_per_contact"],
            r["profit"],
            _range(r["profit_ci"]),
            _percent(r["roi"]),
        ]
        body.append([*cells, r["true_profit"]] if simulated else cells)
    return "\n".join(
        [
            "## Targeting policy\n",
            f"Profit over the {rows[0]['rows']:,} held-out rows against contacting nobody. A contact "
            f"costs {costs['cost_per_contact']:g}; one unit of outcome is worth "
            f"{costs['value_per_outcome']:g}.\n",
            table([*header, "true profit"] if simulated else header, body),
            "Picking the best row of this table and quoting its profit is optimistic: confirm it on "
            "new data.\n",
        ]
    )


def _sensitivity(results: dict[str, dict[str, Any]]) -> str:
    parts = ["## Sensitivity to hidden confounding\n"]
    known = {"e_value": _e_value, "omitted_variable": _omitted_variable}
    for label, result in results.items():
        render = known.get(result["impl"])
        # Stages from plugins have no renderer here; their full result is still in the JSON.
        parts.append(render(result) if render else f"`{label}`: see metrics.json.\n")
    return "\n".join(parts)


def _e_value(r: dict[str, Any]) -> str:
    if r["e_value"] is None:
        return f"E-value of `{r['estimator']}`: n/a, the estimated control risk is not positive.\n"
    return (
        f"E-value of `{r['estimator']}`: {r['e_value']:.2f}, and {r['e_value_ci']:.2f} for the "
        f"interval's end nearest to no effect. A hidden confounder needs at least this risk ratio "
        f"with both treatment and outcome to explain the result away. Scale: {r['scale']} "
        f"({r['risk_ratio']:.2f}).\n"
    )


def _omitted_variable(r: dict[str, Any]) -> str:
    grid_header = ["with treatment \\ with outcome", *[f"{g:g}" for g in r["grid_r2_outcome"]]]
    grid = [[f"{row['r2_treatment']:g}", *row["adjusted"]] for row in r["grid"]]
    benchmarks = [
        [f"{b['times']:g}x {b['covariate']}", b["r2_treatment"], b["r2_outcome"], b["adjusted"]]
        for b in r["benchmarks"]
    ]
    parts = [
        f"Linear regression estimate {_number(r['estimate'])}. Robustness value "
        f"{r['robustness_value']:.1%}: a confounder that explains this share of what is left of "
        "both treatment and outcome brings the estimate to zero. "
        f"{r['robustness_value_significance']:.1%} is enough to lose significance at 5%.\n",
        "Estimate after a confounder with the given partial R2:\n",
        table(grid_header, grid),
    ]
    if benchmarks:
        parts += [
            "Estimate after a confounder as strong as an observed covariate:\n",
            table(["confounder", "R2 with treatment", "R2 with outcome", "estimate"], benchmarks),
        ]
    return "\n".join(parts)


def render_coverage(rows: list[dict[str, Any]], seeds: int) -> str:
    header = ["estimator", "bias", "RMSE", "mean interval width", "coverage"]
    body = [
        [r["estimator"], r["bias"], r["rmse"], r["mean_ci_width"], _percent(r["coverage"])]
        for r in rows
    ]
    return (
        f"Mean true effect {_number(rows[0]['mean_truth'])}, {seeds} seeds, "
        f"nominal coverage 95%.\n\n{table(header, body)}"
    )


def write_run(mx: dict[str, Any], config: AnalysisConfig, target: Path) -> str:
    """Write report.md, metrics.json and config.yaml to `target`; returns the report."""
    text = render_report(mx)
    target.mkdir(parents=True, exist_ok=True)
    (target / "report.md").write_text(text)
    (target / "metrics.json").write_text(json.dumps(mx, indent=2, default=float) + "\n")
    resolved = config.model_dump(mode="json", by_alias=True)
    (target / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    return text
