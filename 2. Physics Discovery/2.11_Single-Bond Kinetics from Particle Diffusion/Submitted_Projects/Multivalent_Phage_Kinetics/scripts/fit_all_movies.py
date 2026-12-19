"""Fit the heterogeneous-mobility CT-HMM to every movie and store everything later stages need.

    python scripts/fit_all_movies.py --part 0 --nparts 2 [--splits data test examples_kinetics examples_bonds]

Per movie (results/fits/<movie_id>.json / .npz / _rows.parquet):
  * N (known from the condition, or selected for test movies - see below), fitted A, delta (fixed),
    sigma^2, u_b = kon*c(t_b) for 12 time bins, kloss, mobility-multiplier weights, D_anchor = A E[s];
  * expected up/down counts and exposures per time bin and per state (Van Loan, end-point conditioned);
  * population bond occupancy B_obs(frame) = sum_i E[k_i] and number of tracked particles per frame;
  * per-row posterior mean / MAP bond number and max posterior (row parquet);
  * submission_new/bonds/<movie_id>.csv  (track_id, frame, bonds = MAP marginal).

N selection (test movies have no condition): dt != 1 s -> N = 6 (all N = 18 conditions use dt = 1 s);
otherwise if the label-free fingerprint q10 (Stage-1 N_fingerprint.csv) >= Q10_CUT -> N = 6; else both
N = 6 and N = 18 are fitted on the same track subsample and the larger log-likelihood wins (same number
of free parameters). The rule is applied to the known-N movies of data/ as well, to measure its accuracy.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from phagekin import baselines as bl
from phagekin.config import RESULTS, ROOT
from phagekin.hmm import CTParams, CTTables, MovieData, ct_expected_counts, e_step_het, fit_ct, fit_ct_fast
from phagekin.io import load_movies, load_tracks

ap = argparse.ArgumentParser()
ap.add_argument("--part", type=int, default=0)
ap.add_argument("--nparts", type=int, default=1)
ap.add_argument("--splits", nargs="+", default=["examples_kinetics", "data", "test", "examples_bonds"])
ap.add_argument("--max_rows", type=int, default=100_000)
ap.add_argument("--only", nargs="*", default=None, help="refit only these movie ids (overwrites existing fits)")
ap.add_argument("--force_N", type=int, default=None, help="with --only: use this N instead of selecting it")
args = ap.parse_args()

FITS = RESULTS / "fits"; FITS.mkdir(parents=True, exist_ok=True)
SUB = ROOT / "submission_new" / "bonds"; SUB.mkdir(parents=True, exist_ok=True)
DELTA, NB = 0.239, 12
GRID = np.linspace(0.7, 1.3, 5)
Q10_CUT = 0.235
BUDGET = 2_000_000
fp = pd.read_csv(RESULTS / "stage1" / "N_fingerprint.csv").set_index("movie_id")


def p_init(md, N, dt):
    D_lad, A0 = bl.ladder(md, N, DELTA, 0.947)
    return CTParams(N=N, dt=dt, A=A0, delta=DELTA, sig2=1e-3, u=np.array([0.01 if N == 6 else 0.004]), kloss=0.01,
                    s_grid=GRID, s_prior=np.full(len(GRID), 1 / len(GRID)))


def select_N(md, dt, movie_id):
    """Return (N, info). Model comparison on a common subsample for ambiguous movies."""
    q10 = float(fp.loc[movie_id, "q10"]) if movie_id in fp.index else np.nan
    if dt != 1.0 or (np.isfinite(q10) and q10 >= Q10_CUT):
        return 6, dict(q10=q10, method="rule")
    rng = np.random.default_rng(1)
    order = rng.permutation(len(md.lengths))
    take = order[:np.searchsorted(np.cumsum(md.lengths[order]), 40_000) + 1]
    sub = md.subset(take)
    ll = {}
    for N in (6, 18):
        p, h = fit_ct(sub, p_init(sub, N, dt), n_iter=15, tol=1e-6, fix_delta=True, budget=BUDGET)
        ll[N] = h[-1]["ll"]
    return (18 if ll[18] > ll[6] else 6), dict(q10=q10, method="LL", ll6=ll[6], ll18=ll[18])


todo = []
for split in args.splits:
    mv = load_movies(split)
    for _, r in mv.iterrows():
        todo.append((split, r))
todo = todo[args.part::args.nparts]
print(f"part {args.part}/{args.nparts}: {len(todo)} movies", flush=True)

for split, r in todo:
    mid = r["movie_id"]
    if args.only is not None:
        if mid not in args.only:
            continue
    elif (FITS / f"{mid}.json").exists():
        continue
    lock = FITS / f"{mid}.lock"
    try:                                  # several workers share one queue: claim the movie atomically
        lock.open("x").close()
    except FileExistsError:
        if args.only is None:
            continue
    t0 = time.time()
    dt = float(r["dt_s"]); n_frames = int(r["n_frames"])
    md = MovieData(load_tracks(split, mid), dt, n_frames, NB)
    N_known = int(r["max_multivalency"]) if "max_multivalency" in r and pd.notna(r.get("max_multivalency")) else None
    nsel, ninfo = (None, {})
    if args.force_N is not None:
        prev = json.load(open(FITS / f"{mid}.json")) if (FITS / f"{mid}.json").exists() else {}
        nsel = args.force_N
        ninfo = {k[5:]: v for k, v in prev.items() if k.startswith("Nsel_")}
        ninfo["method"] = "LL recheck (80k rows)"
    elif split in ("data", "test") and (N_known is None or split == "data"):
        nsel, ninfo = select_N(md, dt, mid)
    N = N_known if N_known is not None else nsel
    mr = args.max_rows if N == 6 else args.max_rows // 2          # N = 18 costs ~9x per row
    p, h = fit_ct_fast(md, p_init(md, N, dt), max_rows=mr, n_iter_sub=30 if N == 6 else 22,
                       n_iter_full=3 if N == 6 else 2, tol=1e-6, fix_delta=True, budget=BUDGET)
    # final E-step on all data with posteriors and expected counts
    tab = CTTables(p, NB)
    st = e_step_het(md, tab, p, BUDGET, want_gamma=True)
    ec = ct_expected_counts(p, st["W"], NB, per_state=True)
    g = st["gamma"]
    kmean = g @ np.arange(1, N + 1)
    kmap = g.argmax(1) + 1
    frames = md.df["frame"].to_numpy()
    B_obs = np.bincount(frames, kmean, n_frames)
    n_obs = np.bincount(frames, minlength=n_frames)
    df_out = md.df[["track_id", "frame"]].copy()
    df_out["bonds"] = kmap
    df_out.to_csv(SUB / f"{mid}.csv", index=False)
    rows = md.df[["track_id", "frame", "t_s"]].copy()
    rows["k_mean"] = kmean.astype(np.float32); rows["k_map"] = kmap.astype(np.int8)
    rows["p_max"] = g.max(1).astype(np.float32)
    if "bonds" in md.df:
        rows["bonds_true"] = md.df["bonds"].to_numpy()
    rows.to_parquet(FITS / f"{mid}_rows.parquet", index=False)
    ps = ec["per_state"]
    np.savez_compressed(FITS / f"{mid}.npz", B_obs=B_obs, n_obs=n_obs, up_b=ec["up"], free_exp_b=ec["free_exp"],
                        dn=ec["dn"], bond_exp=ec["bond_exp"], ps_up=ps["up"], ps_dn=ps["dn"], ps_T=ps["T"],
                        ps_up_b=ps["up_b"], ps_T_b=ps["T_b"], first_frame=md.frame[md.starts],
                        frame0=md.frame0, censored=md.censored, lengths=md.lengths, k_last_mean=kmean[md.starts + md.lengths - 1],
                        s_post=st["s_post"])
    info = dict(movie_id=mid, split=split, dt=dt, n_frames=n_frames, label_fraction=float(r["label_fraction"]),
                condition_id=r.get("condition_id", None) if split != "test" else None,
                N=int(N), N_known=N_known, N_selected=nsel, **{f"Nsel_{k}": v for k, v in ninfo.items()},
                A=p.A, delta=p.delta, sig2=p.sig2, u=np.asarray(p.u).tolist(), kloss=p.kloss,
                s_grid=GRID.tolist(), s_prior=np.asarray(p.s_prior).tolist(), D_anchor=p.D_anchor,
                ll=st["ll"], n_rows=len(md.df), n_tracks=len(md.lengths), n_detach=int((~md.censored).sum()),
                E_steps=len(h), sec=time.time() - t0)
    json.dump(info, open(FITS / f"{mid}.json", "w"))
    print(f"{split}/{mid}: N={N} (known {N_known}, sel {nsel}) D_anchor={p.D_anchor:.3f} kon0={p.u[0]:.5f} "
          f"kloss={p.kloss:.5f} {time.time()-t0:.0f}s", flush=True)
