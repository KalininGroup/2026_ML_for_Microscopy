"""Job-level checkpointing and memory-bounded parallel execution.

Every unit of work writes its own result file as soon as it finishes.  A
rerun skips any job whose file already exists, so an interrupted stage
resumes instead of restarting.  Thread limits are set before numpy is
imported by the worker so that BLAS/OpenMP do not multiply the process count.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Iterable

# Keep nested parallelism off: the outer joblib pool is the only parallelism.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pandas as pd
from joblib import Parallel, delayed


def job_path(outdir: Path, key: str, ext: str = "csv") -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "._-+" else "_" for c in key)
    return outdir / f"{safe}.{ext}"


def is_done(outdir: Path, key: str, ext: str = "csv") -> bool:
    p = job_path(outdir, key, ext)
    return p.exists() and p.stat().st_size > 0


def write_result(obj, outdir: Path, key: str) -> Path:
    """Write one job's result, atomically enough for a resume to be safe."""
    if isinstance(obj, pd.DataFrame):
        p = job_path(outdir, key, "csv")
        tmp = p.with_suffix(".csv.tmp")
        if obj.empty and not len(obj.columns):
            # a job that legitimately produced nothing: record the fact so the
            # rerun skips it, without writing a file pandas cannot parse
            obj = pd.DataFrame([{"job_key": key, "empty_result": True}])
        obj.to_csv(tmp, index=False)
        tmp.replace(p)
    else:
        p = job_path(outdir, key, "json")
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
        tmp.replace(p)
    return p


def collect(outdir: Path, ext: str = "csv") -> pd.DataFrame:
    """Concatenate every completed job result in a checkpoint directory."""
    if not outdir.exists():
        return pd.DataFrame()
    files = sorted(outdir.glob(f"*.{ext}"))
    if not files:
        return pd.DataFrame()
    if ext == "csv":
        frames = []
        for f in files:
            try:
                d = pd.read_csv(f)
            except pd.errors.EmptyDataError:
                continue        # a job with no rows to report; not an error
            if len(d):
                frames.append(d)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return pd.DataFrame([json.loads(f.read_text(encoding="utf-8")) for f in files])


def run_checkpointed(jobs: Iterable[dict], fn: Callable[[dict], object],
                     outdir: Path, key_of: Callable[[dict], str],
                     n_jobs: int = 4, verbose: int = 5,
                     label: str = "jobs") -> pd.DataFrame:
    """Run `fn` over `jobs`, skipping those already checkpointed.

    `fn` must return a DataFrame or a JSON-serialisable object; it is written
    inside the worker, so a killed run keeps everything already finished.
    """
    outdir = Path(outdir)
    jobs = list(jobs)
    todo = [j for j in jobs if not (is_done(outdir, key_of(j), "csv")
                                    or is_done(outdir, key_of(j), "json"))]
    skipped = len(jobs) - len(todo)
    print(f"[{label}] {len(jobs)} total, {skipped} already checkpointed, "
          f"{len(todo)} to run on {n_jobs} worker(s)")

    def _one(job):
        key = key_of(job)
        try:
            res = fn(job)
        except Exception as e:                       # record, do not abort
            res = pd.DataFrame([{"job_key": key, "error": repr(e)}])
        write_result(res, outdir, key)
        return key

    if todo:
        Parallel(n_jobs=n_jobs, verbose=verbose, backend="loky",
                 max_nbytes="64M")(delayed(_one)(j) for j in todo)
    return collect(outdir, "csv")
