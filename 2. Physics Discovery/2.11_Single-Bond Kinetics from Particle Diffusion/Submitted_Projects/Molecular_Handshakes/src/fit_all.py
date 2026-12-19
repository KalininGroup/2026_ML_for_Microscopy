"""Fit the bond-number HMM to every movie and decode bond numbers.

    python -I fit_all.py [--sets examples_bonds,examples_kinetics,data,test] [--laws alpha]
                         [--only MOVIE,...] [--procs 30]

Writes results/fits/<movie>_N<N>_<law>.json (parameters, log-likelihood) and, for the alpha law,
results/bonds/<movie>_N<N>.parquet (track_id, frame, bonds = posterior mode, bonds_vit = Viterbi,
bonds_mean = posterior mean). Test movies (N unknown) are fitted with N = 6 and N = 18 (--testN).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from bondhmm import Model, Movie  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(__import__("os").environ.get("BONDKIN_DATA", ROOT / "data/public"))  # organiser data (Zenodo 24957323)
DATA = DATA_ROOT
RES = ROOT / "results"
FORCE_N = None  # --forceN: fit these N instead (N-choice validation on data movies)
HETERO = True  # per-track D scale mixture (final model); fits without it: results/fits_homog
MAX_STEPS = {6: 100_000, 18: 50_000}  # parameter fit on a random track subset; decoding uses all


def jobs(sets, laws, only=None, testN=(6, 18)):
    cond = pd.read_csv(DATA / "conditions.csv").set_index("condition_id")
    out = []
    for s in sets:
        mv = pd.read_csv(DATA / s / "movies.csv")
        for r in mv.itertuples():
            if only and r.movie_id not in only:
                continue
            Ns = [int(cond.loc[r.condition_id, "max_multivalency"])] if s != "test" else list(testN)
            if FORCE_N:
                Ns = FORCE_N
            for N in Ns:
                for law in laws:
                    out.append(dict(set=s, movie_id=r.movie_id, dt=float(r.dt_s), n_frames=int(r.n_frames),
                                    N=N, law=law, path=str(DATA / s / "tracks" / f"{r.movie_id}.parquet")))
    return out


def run(j):
    try:
        return _run(j)
    except Exception as e:  # one bad movie must not kill the pool
        return f"{j['movie_id']}_N{j['N']}_{j['law']}", f"FAILED {e!r}"


def _run(j):
    tag = f"{j['movie_id']}_N{j['N']}_{j['law']}"
    fo = RES / "fits" / f"{tag}.json"
    if fo.exists():
        return tag, "exists"
    t0 = time.time()
    df = pd.read_parquet(j["path"])
    mv = Movie(df, j["dt"], j["n_frames"])
    m = Model(j["N"], j["law"], hetero=HETERO)
    p = m.fit(mv, max_steps=MAX_STEPS[j["N"]])
    out = dict(j, ll=m.ll, n_params=m.n_params(), n_steps=int((mv.lag > 0).sum()),
               n_tracks=len(mv.tstart), theta=m.th.tolist(),
               **{k: (v.tolist() if isinstance(v, np.ndarray) else float(v)) for k, v in p.items()})
    if j["law"] == "alpha":
        post, vit = m.decode(mv)
        nn = np.arange(1, j["N"] + 1)
        b = pd.DataFrame(dict(track_id=mv.df.track_id.to_numpy(), frame=mv.frame,
                              bonds=(post.argmax(1) + 1).astype(np.int8), bonds_vit=vit.astype(np.int8),
                              bonds_mean=(post @ nn).astype(np.float32)))
        b["track_D_scale"] = np.repeat(m.track_scale, mv.tend - mv.tstart).astype(np.float32)
        if "bonds" in mv.df:
            b["bonds_true"] = mv.df.bonds.to_numpy()
        b.to_parquet(RES / "bonds" / f"{j['movie_id']}_N{j['N']}.parquet", index=False)
    out["fit_s"] = time.time() - t0
    fo.write_text(json.dumps(out, indent=1))
    return tag, f"{out['fit_s']:.0f}s ll={m.ll:.1f}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="examples_bonds,examples_kinetics,data,test")
    ap.add_argument("--laws", default="alpha")
    ap.add_argument("--only", default="")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--testN", default="6,18", help="N values tried for test movies")
    ap.add_argument("--forceN", default="")
    a = ap.parse_args()
    FORCE_N = [int(n) for n in a.forceN.split(",")] if a.forceN else None
    (RES / "fits").mkdir(parents=True, exist_ok=True)
    (RES / "bonds").mkdir(parents=True, exist_ok=True)
    js = jobs(a.sets.split(","), a.laws.split(","), set(a.only.split(",")) if a.only else None,
             [int(n) for n in a.testN.split(",")])
    # biggest first for load balance (N = 18 and long movies)
    js.sort(key=lambda j: -Path(j["path"]).stat().st_size * (3 if j["N"] == 18 else 1))
    print(len(js), "jobs", flush=True)
    with Pool(a.procs) as pool:
        for tag, msg in pool.imap_unordered(run, js):
            print(tag, msg, flush=True)
