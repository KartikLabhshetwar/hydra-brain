"""CLI entrypoint for HydraBrain."""

from __future__ import annotations

import typer
from rich.console import Console

from hydrabrain.data.download import download_herb
from hydrabrain.data.loader import list_products, resolve_split

app = typer.Typer(name="hydrabrain", help="Verifiable Company Brain on HydraDB + SelfGraph")
console = Console()


@app.command()
def download() -> None:
    """Download Salesforce/HERB dataset into data/herb/."""
    stats = download_herb()
    console.print(f"[green]Ready:[/green] {stats['products']} products ({stats['bytes'] / 1e6:.1f} MB)")


@app.command()
def splits() -> None:
    """Show deterministic dev (6) vs held_out (24) product splits."""
    dev = resolve_split("dev")
    held = resolve_split("held_out")
    console.print(f"[bold]Total products:[/bold] {len(list_products())}")
    console.print(f"[cyan]dev ({len(dev)}):[/cyan] {', '.join(dev)}")
    console.print(f"[magenta]held_out ({len(held)}):[/magenta] {', '.join(held)}")


if __name__ == "__main__":
    app()
