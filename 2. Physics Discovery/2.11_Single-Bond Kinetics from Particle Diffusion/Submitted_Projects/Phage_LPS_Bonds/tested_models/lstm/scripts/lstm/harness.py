"""Harness for the official score.py: dummy submissions and score calls.

Used to validate that the submission pipeline (bonds/<movie_id>.csv format and
params_*.csv) is compatible with the official score, before training anything.
"""

import os
import subprocess
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
# The P1_DATOS env var wins; otherwise the repo's data/ folder.
PUBLIC = Path(
    os.environ.get(
        "P1_DATOS", str(ROOT / "data" / "Phage_tracking_kinetics_hackaton" / "public")
    )
)
SCORE = PUBLIC / "score.py"
OUT = ROOT / "outputs" / "lstm"

BOND_EXAMPLES = ["8PXAOX", "BWPU3Z", "9HV39E"]  # examples_bonds, all N=6
KINETICS = PUBLIC / "examples_kinetics" / "kinetics.csv"


def dummy_bonds(loader, out_dir: Path, constant_k: int = 3) -> Path:
    """Write bonds/<movie_id>.csv with constant bonds (dummy) for each movie."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for mid in BOND_EXAMPLES:
        df = loader.load(mid, split="examples_bonds")
        sub = df.select(["track_id", "frame"]).with_columns(
            pl.lit(constant_k).alias("bonds")
        )
        sub.write_csv(out_dir / f"{mid}.csv")
    return out_dir


def dummy_params(out_csv: Path) -> Path:
    """Dummy params = the true values (merge check): log10 error ~ 0."""
    ans = pl.read_csv(KINETICS)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    ans.write_csv(out_csv)
    return out_csv


def run_score_bonds(truth_dir: Path, sub_dir: Path) -> None:
    subprocess.run(
        [sys.executable, str(SCORE), "bonds", str(truth_dir), str(sub_dir)], check=True
    )


def run_score_params(answers: Path, sub: Path) -> None:
    subprocess.run(
        [sys.executable, str(SCORE), "params", str(answers), str(sub)], check=True
    )
