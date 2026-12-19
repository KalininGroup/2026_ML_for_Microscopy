"""Experiment logging to outputs/lstm/experiments.csv (polars)."""

from pathlib import Path

import polars as pl

OUT = Path(__file__).resolve().parents[2] / "outputs" / "lstm"
LOG = OUT / "experiments.csv"

SCHEMA = {"run": pl.String, "exact": pl.Float64, "mae": pl.Float64, "note": pl.String}


def log_run(run: str, metrics: dict[str, float], note: str = "") -> None:
    """Append a run; creates the CSV if it does not exist."""
    OUT.mkdir(parents=True, exist_ok=True)
    row = {"run": run, "exact": metrics["exact"], "mae": metrics["mae"], "note": note}
    df = pl.DataFrame([row], schema=SCHEMA)
    if LOG.exists():
        df = pl.concat([pl.read_csv(LOG, schema=SCHEMA), df])
    df.write_csv(LOG)
