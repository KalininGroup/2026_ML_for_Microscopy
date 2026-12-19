"""Command line interface: ``corrscope info``."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from corrscope import config as config_module
from corrscope import provenance

app = typer.Typer(add_completion=False, help=__doc__)
CONFIG_OPTION = typer.Option(None, "--config", "-c", help="YAML config (default config/default.yaml)")


@app.callback()
def main() -> None:
    """AI-guided correlative microscopy."""


@app.command()
def info(config: Path | None = CONFIG_OPTION) -> None:
    """Show the resolved config and whether the data folders exist."""
    cfg = config_module.load(config)
    meta = provenance.collect(cfg.as_dict(), seed=cfg.seed)
    meta["data"] = {name: cfg.path(name).is_dir() for name in ("data_root", "derived_root")}
    typer.echo(json.dumps(meta, indent=1))


if __name__ == "__main__":
    app()
