"""Run the organisers' score.py (unmodified, as a subprocess), parse its output, log the result.

The scorer is the copy under ``data/raw/`` (identical by MD5 to ``docs/challenge/score.py``). It is
never imported or edited: what it prints is what we report. Only the examples carry truth, so
every score produced here is **in-sample** unless the method was fitted without those movies;
the caller states which (``in_sample``) and the flag goes into the log.

Layout of example predictions (written by ``scripts/make_submission.py``)::

    results/examples/<version>/bonds/<movie_id>.csv   examples_bonds movies
    results/examples/<version>/params.csv             examples_kinetics (and other) movies

Log: ``results/tables/scores_log.md`` (one Markdown table row per scoring run) and the raw
scorer output under ``results/tables/scores/``.
"""

from __future__ import annotations

import io
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import DATA_ROOT, PARAMS, REPO_ROOT
from .provenance import code_version, now_utc

SCORE_PY = DATA_ROOT / "score.py"
EXAMPLES_DIR = REPO_ROOT / "results" / "examples"
SCORES_LOG = REPO_ROOT / "results" / "tables" / "scores_log.md"
RAW_DIR = REPO_ROOT / "results" / "tables" / "scores"

_OVERALL = re.compile(
    r"^(?P<group>\S+)\s+share exact (?P<share>[-\d.]+|nan|NaN) \(of all positions\), mean abs error "
    r"(?P<mae>[-\d.]+|nan|NaN) \(answered\), answered (?P<answered>\d+) of (?P<positions>\d+)",
    re.M,
)


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def run_score_py(*args: str | Path) -> tuple[str, str]:
    """Run ``score.py <args>`` with this interpreter; return (stdout, command as text)."""
    cmd = [sys.executable, str(SCORE_PY), *map(str, args)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=REPO_ROOT)
    shown = "scripts/py " + " ".join(_rel(a) if isinstance(a, Path) else str(a)
                                     for a in [SCORE_PY, *args])
    return out.stdout, shown


def parse_bonds_output(text: str) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Per-movie table and per-group overall lines of ``score.py bonds``."""
    table_part = text.split("\n\n", 1)[0]
    per = pd.read_csv(io.StringIO(table_part), sep=r"\s+")
    overall = {
        m["group"]: {"share_exact": float(m["share"]), "mean_abs_err": float(m["mae"]),
                     "answered": int(m["answered"]), "positions": int(m["positions"])}
        for m in _OVERALL.finditer(text)
    }
    return per, overall


def parse_params_output(text: str) -> pd.DataFrame:
    """The per-group table of ``score.py params`` (notes about missing movies are skipped)."""
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.split()[:1] == ["group"])
    return pd.read_csv(io.StringIO("\n".join(lines[start:])), sep=r"\s+")


@dataclass
class ExampleScores:
    version: str
    bonds_overall: dict[str, float] = field(default_factory=dict)
    bonds_per_movie: pd.DataFrame | None = None
    params: dict[str, float] = field(default_factory=dict)
    params_answered: dict[str, int] = field(default_factory=dict)
    commands: list[str] = field(default_factory=list)
    raw: str = ""


def score_examples(version: str, examples_dir: Path = EXAMPLES_DIR) -> ExampleScores:
    """Score ``results/examples/<version>/`` against examples_bonds and examples_kinetics."""
    vdir = Path(examples_dir) / version
    res = ExampleScores(version=version)
    raw = []
    if (vdir / "bonds").is_dir():
        out, cmd = run_score_py("bonds", DATA_ROOT / "examples_bonds" / "tracks", vdir / "bonds")
        per, overall = parse_bonds_output(out)
        res.bonds_per_movie = per
        res.bonds_overall = overall.get("all", {})
        res.commands.append(cmd)
        raw += [f"$ {cmd}", out]
    if (vdir / "params.csv").exists():
        out, cmd = run_score_py("params", DATA_ROOT / "examples_kinetics" / "kinetics.csv",
                                vdir / "params.csv")
        tab = parse_params_output(out)
        row = tab[tab["group"] == "all"].iloc[0]
        for p in PARAMS:
            if f"{p}_mean_abs_log10_err" in tab:
                res.params[p] = float(row[f"{p}_mean_abs_log10_err"])
                res.params_answered[p] = int(row[f"{p}_answered"])
        res.commands.append(cmd)
        raw += [f"$ {cmd}", out]
    res.raw = "\n".join(raw)
    return res


LOG_HEADER = (
    "# Score log\n\n"
    "One row per scoring run of the organisers' `score.py` (unmodified) on the example movies.\n"
    "`in-sample` says whether the method's constants or choices were tuned on these same movies.\n"
    "Raw scorer output: `results/tables/scores/`.\n\n"
    "| date (UTC) | code | version | what | in-sample | bonds share exact (all) | "
    "bonds per movie | kon | koff | kdig | D_anchor | raw output |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|---|\n"
)


def log_scores(res: ExampleScores, what: str, in_sample: str, log_path: Path = SCORES_LOG,
               raw_dir: Path = RAW_DIR) -> Path:
    """Append one row to the score log and save the raw scorer output; return the raw file."""
    stamp = now_utc()
    code = code_version()
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{stamp.replace(':', '')}_{res.version}.txt"
    raw_path.write_text(f"# {stamp} code {code} version {res.version}: {what}\n\n{res.raw}\n")
    if not log_path.exists():
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(LOG_HEADER)
    per = ""
    if res.bonds_per_movie is not None:
        per = ", ".join(f"{r.movie_id} {r.share_exact:.3f}" for r in res.bonds_per_movie.itertuples())
    share = res.bonds_overall.get("share_exact")
    cells = [
        stamp, code, res.version, what.replace("|", "/"), in_sample,
        f"{share:.3f}" if share is not None else "—", per or "—",
        *[f"{res.params[p]:.3f}" if p in res.params else "—" for p in PARAMS],
        f"`{_rel(raw_path)}`",
    ]
    with log_path.open("a") as fh:
        fh.write("| " + " | ".join(cells) + " |\n")
    return raw_path
