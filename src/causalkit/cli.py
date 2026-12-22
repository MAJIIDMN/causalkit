"""`causalkit` command line."""

from __future__ import annotations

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
