"""Stage 1b - full-dataset feature extraction.

Processes one movie at a time: the spot table is read once, grouped once, and
every trajectory of that movie is extracted from the in-memory arrays.  Each
movie is checkpointed atomically, so an interrupted run resumes without
recomputing completed movies.

Usage
-----
    python run/f1b_extract.py --benchmark     measure throughput only
    python run/f1b_extract.py                 full run (resumes)
    python run/f1b_extract.py --assemble      assemble outputs from checkpoints
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from vfpfull import ckpt
from vfpfull.config import (DATASETS, N_JOBS, OUT, P, SPOTS, ensure_out,
                            write_versions)
from vfpfull.extract import META_COLS, extract_movie

CK = OUT / "_checkpoints" / "extract"
BLOCKS = ("F1", "F2", "F3", "SUP", "QC", "ERR")


def load_inputs():
    tracks = pd.read_parquet(DATASETS / "tracks.parquet")
    segs = pd.read_parquet(DATASETS / "segments.parquet")
    segs = segs[segs["analysis"] == "All"]
    return tracks, segs


def run_movie(mid, tracks_m, segs_m):
    """Extract one movie and write its checkpoint.  Returns a timing record."""
    t0 = time.time()
    sp = pd.read_parquet(SPOTS / f"{mid}.parquet")
    t_io = time.time() - t0
    sp = sp[sp.track_id.isin(set(tracks_m.track_id))]
    t1 = time.time()
    f1, f2, f3, sup, qc, err = extract_movie(mid, tracks_m, segs_m, sp)
    t_feat = time.time() - t1
    d = CK / mid
    d.mkdir(parents=True, exist_ok=True)
    for name, df in zip(BLOCKS, (f1, f2, f3, sup, qc, err)):
        ckpt.write_df(d, name, df)
    return dict(movie_id=mid, n_tracks=len(tracks_m), n_spots=len(sp),
                n_extracted=len(f1), n_errors=len(err),
                io_s=t_io, feature_s=t_feat, total_s=time.time() - t0)


def peak_rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except Exception:
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=N_JOBS)
    args = ap.parse_args()

    ensure_out()
    write_versions()
    log_path = OUT / "logs" / ("stage1b_benchmark.txt" if args.benchmark
                               else "stage1b_extract.txt")

    tracks, segs = load_inputs()
    movies = sorted(tracks.movie_id.unique())

    if args.assemble:
        return assemble(tracks)

    if args.benchmark:
        # representative selection: short/long tracks, several frame intervals,
        # single- and multi-state, different wells and movies
        prof = (tracks.groupby("movie_id")
                .agg(n=("track_id", "size"), dt=("frame_interval_s", "first"),
                     dur=("duration_s", "median"),
                     multi=("n_segments_all", lambda s: float((s > 1).mean())),
                     well=("well_id", "first"), cell=("cell_line", "first"))
                .reset_index())
        pick = pd.concat([
            prof.nlargest(3, "n"), prof.nsmallest(2, "n"),
            prof.nlargest(2, "dur"), prof.nlargest(2, "multi"),
            prof.sort_values("dt").groupby(prof.dt.round(3)).head(1),
        ]).drop_duplicates("movie_id").head(12)
        pr = ckpt.Progress("Stage 1/6 - extraction BENCHMARK", len(pick), log_path)
        pr.note(f"selection spans dt {sorted(pick.dt.round(4).unique())}, "
                f"wells {pick.well.nunique()}, cells {sorted(pick.cell.unique())}")
        recs = []
        for mid in pick.movie_id:
            tm = tracks[tracks.movie_id == mid]
            sm = segs[segs.track_id.isin(set(tm.track_id))]
            r = run_movie(mid, tm, sm)
            recs.append(r)
            pr.step(mid, extra=f"{r['n_extracted']} tracks in {r['total_s']:.1f}s")
        B = pd.DataFrame(recs)
        B.to_csv(P("features", "extraction_benchmark.csv"), index=False)
        tot_t, tot_tr, tot_sp = B.total_s.sum(), B.n_tracks.sum(), B.n_spots.sum()
        io_frac = B.io_s.sum() / tot_t
        all_tr, all_sp = len(tracks), int(tracks.n_spots.sum())
        pr.note(f"benchmark: {tot_tr} trajectories, {tot_sp} positions, {tot_t:.1f} s")
        pr.note(f"throughput: {tot_tr/tot_t:.1f} traj/s, {tot_sp/tot_t:,.0f} pos/s")
        pr.note(f"I/O fraction {io_frac:.1%}; bottleneck = "
                f"{'I/O' if io_frac > 0.5 else 'feature computation'}")
        pr.note(f"peak RSS this process: {peak_rss_mb():.0f} MB")
        pr.note(f"full dataset: {all_tr} trajectories, {all_sp:,} positions")
        pr.note(f"estimated serial runtime: {all_tr/(tot_tr/tot_t)/60:.1f} min; "
                f"with {args.n_jobs} workers ~{all_tr/(tot_tr/tot_t)/60/args.n_jobs:.1f} min")
        pr.finish(str(P('features', 'extraction_benchmark.csv')))
        return

    # ------------------------------------------------------------ full run
    todo = [m for m in movies if not (CK / m / "F1.parquet").exists()]
    pr = ckpt.Progress("Stage 1/6 - Feature extraction", len(movies), log_path)
    pr.note(f"{len(movies)} movies total, {len(movies)-len(todo)} already "
            f"checkpointed, {len(todo)} to process, {args.n_jobs} workers")
    pr.done = len(movies) - len(todo)

    groups = {m: (tracks[tracks.movie_id == m],
                  segs[segs.movie_id == m]) for m in todo}

    batch = max(1, args.n_jobs)
    recs = []
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        out = Parallel(n_jobs=args.n_jobs, backend="loky", max_nbytes=None)(
            delayed(run_movie)(m, groups[m][0], groups[m][1]) for m in chunk)
        recs.extend(out)
        ntr = sum(r["n_extracted"] for r in recs)
        for r in out:
            pr.step(r["movie_id"], extra=f"{r['n_extracted']} traj")
        pr.note(f"cumulative this run: {ntr} trajectories extracted")
    if recs:
        pd.DataFrame(recs).to_csv(P("features", "extraction_timing.csv"), index=False)
    pr.finish(str(CK))
    assemble(tracks)


def assemble(tracks):
    """Collect per-movie checkpoints into the Stage 1 output tables."""
    pr = ckpt.Progress("Stage 1/6 - assembly", len(BLOCKS),
                       OUT / "logs" / "stage1b_assemble.txt")
    out = {}
    for name in BLOCKS:
        parts = []
        for d in sorted(CK.iterdir()):
            p = d / f"{name}.parquet"
            if not p.exists():
                continue
            df = pd.read_parquet(p)
            if df.empty or list(df.columns) == ["_empty"]:
                continue
            parts.append(df)
        out[name] = pd.concat(parts) if parts else pd.DataFrame()
        pr.step(name, extra=f"{len(out[name])} rows")

    F1, F2, F3, SUP, QC, ERR = (out[k] for k in BLOCKS)
    ids = F1.index
    if not ids.is_unique:
        raise ValueError("duplicate track_id after assembly")
    for n, df in (("F2", F2), ("F3", F3), ("SUP", SUP), ("QC", QC)):
        if not df.index.equals(ids):
            raise ValueError(f"{n}: index does not match F1 - alignment failure")

    meta = (tracks.set_index("track_id")
            .reindex(ids)[[c for c in META_COLS if c in tracks.columns]])
    meta["session"] = tracks.set_index("track_id").reindex(ids)["experiment"]
    meta["condition"] = (meta.virus.str.replace("HCoV-", "", regex=False) + " | "
                         + meta.variant.astype(str) + " | " + meta.virus_state.astype(str))
    meta["cell_condition"] = meta.cell_line.astype(str) + " | " + meta.condition
    meta["session_well"] = meta.session.astype(str) + " | " + meta.well_id.astype(str)
    meta["frame_interval_ms"] = (meta.frame_interval_s * 1000).round(1)
    meta["is_multistate"] = SUP["is_multistate"].astype(int)
    meta["occupied_state_set"] = SUP["occupied_state_set"]
    meta["n_transitions"] = SUP["n_transitions"]

    F1.to_parquet(P("features", "F1_primary.parquet"))
    F2.to_parquet(P("features", "F2_primary.parquet"))
    F3.to_parquet(P("features", "F3_primary.parquet"))
    SUP.to_parquet(P("features", "temporal_supplementary.parquet"))
    QC.to_parquet(P("features", "feature_QC.parquet"))
    meta.to_parquet(P("features", "trajectory_metadata.parquet"))
    (ERR if len(ERR) else pd.DataFrame(columns=["track_id", "movie_id", "error", "message"])
     ).to_csv(P("features", "feature_extraction_errors.csv"), index=False)

    pr.note(f"F1 {F1.shape} F2 {F2.shape} F3 {F3.shape} SUP {SUP.shape} "
            f"QC {QC.shape} meta {meta.shape}")
    pr.note(f"extraction errors: {len(ERR)}")
    pr.note(f"multi-state: {int(meta.is_multistate.sum())} "
            f"({100*meta.is_multistate.mean():.2f}%) of {len(meta)}")
    pr.finish(str(OUT / "features"))


if __name__ == "__main__":
    main()
