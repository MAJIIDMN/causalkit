"""`causalkit` command line."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer
from yaml import YAMLError

from causalkit.core.registry import REGISTRIES

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
data_app = typer.Typer(no_args_is_help=True, help="Create or fetch datasets.")
app.add_typer(data_app, name="data")

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", help="Analysis config YAML.")]
OverrideOpt = Annotated[
    list[str] | None, typer.Option("--override", "-o", help="key.path=value, repeatable.")
]
OutOpt = Annotated[
    Path | None, typer.Option(help="Parent folder of the results (default: output_dir).")
]


@contextmanager
def _clean_errors() -> Iterator[None]:
    """Problems with the config or the data end in one line, not a traceback."""
    try:
        yield
    except (ValueError, KeyError, OSError, ImportError, YAMLError) as e:
        message = e.args[0] if isinstance(e, KeyError) and e.args else e
        typer.echo(f"error: {message}", err=True)
        raise typer.Exit(1) from e


@app.callback()
def main() -> None:
    """Estimate treatment effects, rank who to treat, and price the decision."""


@app.command()
def stages() -> None:
    """List every registered implementation per stage."""
    for kind, registry in REGISTRIES.items():
        typer.echo(f"{kind}:")
        for name in registry.names():
            typer.echo(f"  {name:<18} {registry.describe(name)}")


@app.command()
def power(
    effect: Annotated[float, typer.Option(help="Smallest absolute difference worth detecting.")],
    baseline: Annotated[float | None, typer.Option(help="Control rate, for a 0/1 outcome.")] = None,
    sd: Annotated[float | None, typer.Option(help="Outcome SD, for a continuous outcome.")] = None,
    power: Annotated[float, typer.Option(help="Chance of finding the effect.")] = 0.8,
    alpha: Annotated[float, typer.Option(help="Two-sided false-positive rate.")] = 0.05,
    treated_share: Annotated[float, typer.Option(help="Share of rows treated.")] = 0.5,
) -> None:
    """Rows needed per arm. Give --baseline for a rate or --sd for a mean."""
    from causalkit.power import sample_size_means, sample_size_proportions

    if (baseline is None) == (sd is None):
        raise typer.BadParameter("give exactly one of --baseline or --sd")
    try:
        if baseline is not None:
            size = sample_size_proportions(baseline, effect, power, alpha, treated_share)
        else:
            size = sample_size_means(sd, effect, power, alpha, treated_share)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    typer.echo(f"treated {size.treated}, control {size.control}, total {sum(size)}")


def _analyse(
    command: str,
    sections: Sequence[str],
    config: Path,
    override: list[str] | None,
    out_dir: Path | None,
) -> None:
    from causalkit.config import load_config, parse_overrides
    from causalkit.pipeline import run as run_sections
    from causalkit.report import write_run

    with _clean_errors():
        loaded = load_config(config, parse_overrides(override))
        target = (out_dir or loaded.output_dir) / loaded.name / command
        text = write_run(run_sections(loaded, sections), loaded, target)
    typer.echo(text)
    typer.echo(f"wrote {target}/")


@app.command()
def run(config: ConfigOpt, override: OverrideOpt = None, out_dir: OutOpt = None) -> None:
    """Every section below in one report."""
    from causalkit.pipeline import SECTIONS

    _analyse("run", SECTIONS, config, override, out_dir)


@app.command()
def experiment(config: ConfigOpt, override: OverrideOpt = None, out_dir: OutOpt = None) -> None:
    """Read a randomised test: difference, lift, sample ratio check, detectable effect."""
    _analyse("experiment", ["experiment"], config, override, out_dir)


@app.command()
def estimate(config: ConfigOpt, override: OverrideOpt = None, out_dir: OutOpt = None) -> None:
    """Average effect by every listed estimator, with overlap and balance."""
    _analyse("estimate", ["estimate"], config, override, out_dir)


@app.command()
def uplift(config: ConfigOpt, override: OverrideOpt = None, out_dir: OutOpt = None) -> None:
    """Uplift models on held-out rows, and what targeting with them earns."""
    _analyse("uplift", ["uplift"], config, override, out_dir)


@app.command()
def sensitivity(config: ConfigOpt, override: OverrideOpt = None, out_dir: OutOpt = None) -> None:
    """How strong a hidden confounder must be to change the conclusion."""
    _analyse("sensitivity", ["sensitivity"], config, override, out_dir)


@app.command()
def coverage(
    config: ConfigOpt,
    override: OverrideOpt = None,
    seeds: Annotated[int, typer.Option(min=2, help="Simulated datasets to draw.")] = 50,
    out_dir: OutOpt = None,
) -> None:
    """Bias and interval coverage per estimator over many simulated datasets."""
    import json

    from causalkit.config import load_config, parse_overrides
    from causalkit.coverage import coverage as measure
    from causalkit.report import render_coverage

    with _clean_errors():
        loaded = load_config(config, parse_overrides(override))
        rows = measure(loaded, seeds)
        target = (out_dir or loaded.output_dir) / loaded.name / "coverage"
        target.mkdir(parents=True, exist_ok=True)
        text = render_coverage(rows, seeds)
        (target / "report.md").write_text(text)
        (target / "coverage.json").write_text(json.dumps(rows, indent=2) + "\n")
    typer.echo(text)
    typer.echo(f"wrote {target}/")


@data_app.command("simulate")
def data_simulate(
    config: ConfigOpt,
    out: Annotated[Path, typer.Option(help="CSV to write.")],
    override: OverrideOpt = None,
) -> None:
    """Write the dataset of a config to a CSV, with its true effects when simulated."""
    from causalkit.config import load_config, parse_overrides
    from causalkit.core.registry import DATASETS

    with _clean_errors():
        loaded = load_config(config, parse_overrides(override))
        frame = DATASETS.create(loaded.dataset, schema=loaded.data_schema).load()
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out, index=False)
    typer.echo(f"wrote {out}: {len(frame)} rows, columns {', '.join(frame.columns)}")


@data_app.command("hillstrom")
def data_hillstrom(
    out: Annotated[Path, typer.Option(help="Where the CSV goes.")] = Path("data/hillstrom.csv"),
) -> None:
    """Download the Hillstrom email experiment and check its hash."""
    from causalkit.data.loaders import fetch_hillstrom

    with _clean_errors():
        path = fetch_hillstrom(out)
    typer.echo(f"{path} is the published file ({path.stat().st_size:,} bytes)")
