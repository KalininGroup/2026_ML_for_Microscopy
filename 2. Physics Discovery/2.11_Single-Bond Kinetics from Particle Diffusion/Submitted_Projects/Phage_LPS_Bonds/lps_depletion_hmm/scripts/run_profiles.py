"""WP5: LPS-depletion profiles of every movie (bondkin.depletion) -> data/processed/profiles/.

    scripts/py scripts/run_profiles.py --fit-version v2 --jobs 20
    scripts/py scripts/run_profiles.py --fit-version v2 --sets examples_kinetics

Per movie, from its κ = 0 fit (data/processed/fits/<fit-version>/) and decoding
(data/processed/posteriors/<fit-version>/): the bond load A(t) from the posterior mean k
(label-fraction corrected), then the binding-clock profile over c_end = c(T) (kon, kloss and the
per-track scales re-fitted at every value, each track's binding and loss multipliers integrated;
model in bondkin.depletion; dt = 0.2 s movies thinned to one position per second for this
clock, ``--thin-to-s``) and the landing-clock profile on the same grid. N, δ, σ², p_gap are those of
the fit (test movies: the provisional N of the fit run, flagged). Writes
<set>/<movie_id>.csv (the profile) and <movie_id>.json (summary: peak, 95 % interval and
drop at c_end = 1 of each clock). Resumable unless --force. Deterministic. A movie is claimed
by a <movie_id>.claim file while it runs, so several runs on one output folder (e.g. one pool
heaviest-first, one --reverse) never compute the same movie twice; a claim left by a dead run on
this host is taken over, one from another host is respected (delete it by hand if that run died).

--rescan-from-peak: for movies whose profile already exists, scan again from its maximum up to
c_end = 1, warm-started from the maximum's optimum, and keep at every c_end the better of the two
optimisations (both are lower bounds on the profile; the first scan is kept as
<movie_id>_scan1.csv). For profiles where the first scan, warm-started from c_end = 1, jumped to a
better local optimum part-way down (non-unimodal profile), which leaves the points above it too low.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

import bondkin
from bondkin.constants import load_constants
from bondkin.depletion import C_END_GRID, STOP_DROP, profile_movie, read_profile
from bondkin.prep import prepare_movie, thin_steps
from bondkin.provenance import code_version, now_utc


class _FitView:
    """The attributes of fit.MovieFit that profile_movie needs, from a stored fit summary."""

    def __init__(self, d: dict):
        for k in ("n_sites", "delta", "sigma2_um2", "p_gap", "tau_D", "kon_per_s",
                  "kloss_per_s", "D_anchor_um2_s"):
            setattr(self, k, d[k])


def _alive(pid: int) -> bool:
    """True if a process with this id exists on this host."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _claim(path: Path) -> bool:
    """Claim a movie for this process: create ``path`` exclusively with "host pid time". False if
    another live process on this host, or any process on another host, holds the claim."""
    host = socket.gethostname()
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                owner, pid = path.read_text().split()[:2]
                pid = int(pid)
            except (OSError, ValueError):
                return False
            if owner == host and not _alive(pid):
                path.unlink(missing_ok=True)    # stale claim of a dead run on this host
                continue
            return False
        with os.fdopen(fd, "w") as fh:
            fh.write(f"{host} {os.getpid()} {now_utc()}\n")
        return True
    return False


def run_movie(fit_version: str, out_version: str, set_name: str, movie_id: str, consts: dict,
              force: bool, thin_to_s: float, nodes: dict, rescan: bool = False) -> dict:
    out = bondkin.PROCESSED_DIR / "profiles" / out_version / set_name
    js = out / f"{movie_id}.json"
    grid, merge_with = C_END_GRID, None
    if rescan:
        if not js.exists():
            return {"set": set_name, "movie_id": movie_id, "status": "no profile to rescan"}
        first = out / f"{movie_id}_scan1.csv"
        if not first.exists():
            first.write_text((out / f"{movie_id}.csv").read_text())
        p1 = pd.read_csv(first)
        c_peak = float(p1.c_end[p1.ll_bind.idxmax()])
        grid = np.round(np.arange(c_peak, 1.00001, 0.05), 2)   # ascending, from the maximum
        merge_with = first
        top = p1.loc[p1.ll_bind.idxmax()]   # start from the maximum's optimum
        nodes = {**nodes, "start": {"kon_per_s": float(top.kon_per_s),
                                    "kloss_per_s": float(top.kloss_per_s),
                                    "drift0": float(top.get("drift_beta", 0.0))}}
    elif js.exists() and not force:
        return {"set": set_name, "movie_id": movie_id, "status": "skipped"}
    out.mkdir(parents=True, exist_ok=True)
    claim = out / f"{movie_id}.claim"
    if not _claim(claim):
        return {"set": set_name, "movie_id": movie_id, "status": "claimed by another run"}
    try:
        return _profile_one(fit_version, out_version, set_name, movie_id, consts, thin_to_s,
                            nodes, out, js, grid, merge_with)
    finally:
        claim.unlink(missing_ok=True)


def _profile_one(fit_version: str, out_version: str, set_name: str, movie_id: str,
                 consts: dict, thin_to_s: float, nodes: dict, out: Path, js: Path,
                 grid: np.ndarray = C_END_GRID, merge_with: Path | None = None) -> dict:
    """Profile one movie and write its CSV, JSON and _finished.txt line (see module doc). With
    ``merge_with`` (a first scan), keep at every c_end the better of the two optimisations."""
    with threadpool_limits(1):
        t0 = time.perf_counter()
        st = prepare_movie(set_name, movie_id)
        fd = bondkin.PROCESSED_DIR / "fits" / fit_version / set_name
        f = json.loads((fd / f"{movie_id}.json").read_text())
        tr = pd.read_parquet(fd / f"{movie_id}_tracks.parquet").set_index("track_id"
                                                                           ).loc[st.track_ids]
        post = pd.read_parquet(bondkin.PROCESSED_DIR / "posteriors" / fit_version / set_name /
                               f"{movie_id}.parquet")
        km = pd.DataFrame({"track_id": st.track_id, "frame": st.frame}).merge(
            post[["track_id", "frame", "k_mean"]], on=["track_id", "frame"], how="left"
        ).k_mean.to_numpy()
        if np.isnan(km).any():
            raise ValueError(f"{movie_id}: posterior does not cover every position")
        factor = max(1, int(round(thin_to_s / st.dt_s))) if thin_to_s > 0 else 1
        kw = dict(nodes)
        start = kw.pop("start", None)
        fv = _FitView(f)
        if start is not None:   # --rescan-from-peak: rates and drift of the first scan's maximum
            fv.kon_per_s, fv.kloss_per_s = start["kon_per_s"], start["kloss_per_s"]
            kw["drift0"] = start["drift0"]
        lref = float(kw.pop("held_lref", 0.0))
        if lref > 0:   # 07 § 6.5 variant: L0 = L_ref·rel_lps_conc of the movie
            mv = bondkin.load_movies(set_name).set_index("movie_id")
            kw["held_L0"] = lref * float(mv.loc[movie_id, "rel_lps_conc"])
        # live progress, one line per alternation: results/logs/profiles/<version>/<movie>.log
        logdir = bondkin.REPO_ROOT / "results" / "logs" / "profiles" / out_version
        logdir.mkdir(parents=True, exist_ok=True)
        tag = "_rescan" if merge_with is not None else ""
        with open(logdir / f"{movie_id}{tag}.log", "w") as lf, contextlib.redirect_stdout(lf):
            print(f"{now_utc()} {set_name}/{movie_id}: {st.n_tracks} tracks, N = "
                  f"{f['n_sites']}, dt = {st.dt_s} s, thinned ×{factor}", flush=True)
            pr, load = profile_movie(st, fv, tr.x_hat.to_numpy(), tr.x_sd.to_numpy(),
                                     km, grid, steps_fit=thin_steps(st, factor),
                                     tau_on=consts["rate_spread"]["tau_on"],
                                     tau_loss=consts["rate_spread"]["tau_loss"],
                                     stop_drop=STOP_DROP, verbose=True, **kw)
            print(f"{now_utc()} done in {time.perf_counter() - t0:.0f} s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    n_improved = 0
    if merge_with is not None:
        p1 = pd.read_csv(merge_with).assign(scan=1)
        both = pd.concat([p1, pr.assign(scan=2)], ignore_index=True)
        best = both.sort_values("ll_bind", ascending=False).drop_duplicates("c_end")
        n_improved = int(((best.scan == 2) & best.c_end.isin(p1.c_end)).sum())
        pr = best.sort_values("c_end", ascending=False).reset_index(drop=True)
    pr.to_csv(out / f"{movie_id}.csv", index=False, float_format="%.12g")
    rb = read_profile(pr.c_end, pr.ll_bind)
    rl = read_profile(pr.c_end, pr.ll_land)
    rs = read_profile(pr.c_end, pr.ll_bind + pr.ll_land)
    summary = {"set": set_name, "movie_id": movie_id, "fit_version": fit_version,
               "n_sites": f["n_sites"], "n_sites_source": f.get("n_sites_source"),
               "A_total_bond_s": load.A_total, "B_all_end": float(load.B_all[-60:].mean()),
               "label_fraction": st.label_fraction,
               **{f"bind_{k}": v for k, v in rb.items()},
               "bind_drift_beta": float(pr.drift_beta.iloc[int(np.argmax(pr.ll_bind.to_numpy()))])
               if "drift_beta" in pr else 0.0,
               **{f"land_{k}": v for k, v in rl.items()},
               **{f"sum_{k}": v for k, v in rs.items()},
               "n_grid": int(len(pr)), "thin_factor": factor,
               **{k: v for k, v in nodes.items() if k != "start"},
               "rescanned_from_peak": merge_with is not None, "n_points_improved": n_improved,
               "code": code_version(), "created_utc": now_utc(),
               "seconds": time.perf_counter() - t0}
    js.write_text(json.dumps(summary, indent=1))
    with open(bondkin.REPO_ROOT / "results" / "logs" / "profiles" / out_version /
              "_finished.txt", "a") as fh:
        fh.write(f"{now_utc()} {set_name}/{movie_id} c(T) = {rb['c_hat']:.3f} "
                 f"[{rb['c_lo']:.3f}, {rb['c_hi']:.3f}] in {summary['seconds']:.0f} s"
                 f"{f' (rescan from peak, {n_improved} points improved)' if merge_with else ''}\n")
    return {**summary, "status": "done"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fit-version", default="v2")
    ap.add_argument("--out-version", default=None, help="default: the fit version")
    ap.add_argument("--sets", nargs="+", default=list(bondkin.SETS), choices=bondkin.SETS)
    ap.add_argument("--movies", nargs="*", help="restrict to these movie ids")
    ap.add_argument("--jobs", type=int, default=20)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--reverse", action="store_true", help="cheapest movies first")
    ap.add_argument("--thin-to-s", type=float, default=1.0,
                    help="binding clock on every round(this/dt)-th frame (0: no thinning)")
    ap.add_argument("--u-nodes", type=int, default=3)
    ap.add_argument("--v-nodes", type=int, default=3)
    ap.add_argument("--x-nodes", type=int, default=1)
    ap.add_argument("--held-lref", type=float, default=0.0,
                    help="07 § 6.5 variant: LPS held by bonds unavailable, with this L_ref (bonds)")
    ap.add_argument("--drift", action="store_true",
                    help="re-fit a mobility drift β with the rates at every c_end")
    ap.add_argument("--rescan-from-peak", action="store_true",
                    help="existing profiles: scan again from the maximum up to c_end = 1, keep the "
                         "better optimum at every c_end (see module doc)")
    args = ap.parse_args(argv)
    nodes = {"u_nodes": args.u_nodes, "v_nodes": args.v_nodes, "nodes": args.x_nodes,
             "drift": args.drift}
    if args.held_lref > 0:
        nodes["held_lref"] = args.held_lref
    consts = load_constants()
    out_version = args.out_version or args.fit_version
    jobs = []
    for s in args.sets:
        mv = bondkin.load_movies(s)
        for _, r in mv.iterrows():
            if not args.movies or r.movie_id in args.movies:
                # cost ∝ N² × thinned positions: N = 18 first, for load balance
                n = float(r.get("max_multivalency", 6) or 6)
                n = 6.0 if np.isnan(n) else n
                jobs.append((s, r.movie_id, n**2 * min(float(r.n_frames), 3600.0)
                             * float(r.n_tracks) / max(float(r.label_fraction), 1e-3) ** 0))
    jobs.sort(key=lambda j: -j[2])
    if args.reverse:   # a second process can work the queue from the cheap end
        jobs = jobs[::-1]
    print(f"{now_utc()} profiles {out_version} (fits {args.fit_version}): {len(jobs)} movies, "
          f"{args.jobs} workers, code {code_version()}", flush=True)
    t0 = time.perf_counter()
    rows = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_movie)(args.fit_version, out_version, s, m, consts, args.force,
                           args.thin_to_s, nodes, args.rescan_from_peak)
        for s, m, _ in jobs)
    df = pd.DataFrame(rows)
    print(f"done in {time.perf_counter() - t0:.0f} s")
    print(df.groupby(["set", "status"]).size().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
