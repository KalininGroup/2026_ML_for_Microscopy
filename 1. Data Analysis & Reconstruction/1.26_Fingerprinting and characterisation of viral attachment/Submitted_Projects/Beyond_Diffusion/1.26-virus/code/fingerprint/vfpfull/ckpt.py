"""Atomic, resumable checkpointing keyed by job name."""
from __future__ import annotations

import re
import time
from pathlib import Path

import pandas as pd

_SAFE = re.compile(r"[^0-9A-Za-z_.+=-]")


def key_to_name(key: str) -> str:
    return _SAFE.sub("_", key)


def job_path(outdir: Path, key: str, suffix: str = ".parquet") -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir / f"{key_to_name(key)}{suffix}"


def is_done(outdir: Path, key: str, suffix: str = ".parquet") -> bool:
    return job_path(outdir, key, suffix).exists()


def write_df(outdir: Path, key: str, df: pd.DataFrame, suffix: str = ".parquet") -> Path:
    """Write atomically.  An empty frame is still recorded, as a stub."""
    p = job_path(outdir, key, suffix)
    tmp = p.with_suffix(p.suffix + ".tmp")
    if df is None or df.empty:
        df = pd.DataFrame({"_empty": [True]})
    if suffix == ".parquet":
        df.to_parquet(tmp)
    else:
        df.to_csv(tmp, index=False)
    tmp.replace(p)
    return p


def read_df(outdir: Path, key: str, suffix: str = ".parquet") -> pd.DataFrame | None:
    p = job_path(outdir, key, suffix)
    if not p.exists():
        return None
    df = pd.read_parquet(p) if suffix == ".parquet" else pd.read_csv(p)
    if list(df.columns) == ["_empty"]:
        return pd.DataFrame()
    return df


def collect(outdir: Path, suffix: str = ".parquet", keep_index: bool = True) -> pd.DataFrame:
    """Concatenate every checkpoint in a directory, skipping stubs."""
    parts = []
    for p in sorted(Path(outdir).glob(f"*{suffix}")):
        try:
            df = pd.read_parquet(p) if suffix == ".parquet" else pd.read_csv(p)
        except Exception:
            continue
        if df.empty or list(df.columns) == ["_empty"]:
            continue
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, axis=0) if keep_index else pd.concat(parts, ignore_index=True)


class Progress:
    """Numeric progress reporting, flushed immediately."""

    def __init__(self, stage: str, total: int, log_path: Path | None = None):
        self.stage, self.total, self.done = stage, total, 0
        self.failed = 0
        self.t0 = time.time()
        self.log_path = log_path
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)

    def _emit(self, msg: str) -> None:
        print(msg, flush=True)
        if self.log_path is not None:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(msg + "\n")

    def step(self, task: str, n: int = 1, failed: bool = False, extra: str = "") -> None:
        self.done += n
        if failed:
            self.failed += n
        el = time.time() - self.t0
        rate = self.done / el if el > 0 else 0.0
        rem = (self.total - self.done) / rate if rate > 0 else float("nan")
        self._emit(f"{self.stage}: {self.done}/{self.total} | {task}"
                   f"{(' | ' + extra) if extra else ''}"
                   f" | elapsed {el/60:.1f} min"
                   f" | eta {rem/60:.1f} min"
                   f"{f' | failed {self.failed}' if self.failed else ''}")

    def note(self, msg: str) -> None:
        self._emit(f"{self.stage}: {msg}")

    def finish(self, where: str = "") -> None:
        el = time.time() - self.t0
        self._emit(f"{self.stage}: COMPLETE {self.done}/{self.total}"
                   f"{f', {self.failed} failed' if self.failed else ''}"
                   f" in {el/60:.1f} min"
                   f"{f' | outputs: {where}' if where else ''}")
