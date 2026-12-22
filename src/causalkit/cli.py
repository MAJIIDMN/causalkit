"""`causalkit` command line."""

from __future__ import annotations

from typing import Annotated

import typer

from causalkit.core.registry import REGISTRIES

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)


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
