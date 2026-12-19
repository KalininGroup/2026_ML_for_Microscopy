"""Complete pipeline: parameters and bond traces for every movie, official scores on the public truth.

    python -I src/solve_all.py [--run-fits] [--procs 8]

Stages (cached outputs are reused; --run-fits re-runs the expensive stages):
  1. HMM fits per movie (fit_all.py): D1, alpha, per-track D scatter, kon, gamma, c(t).
  2. Bond-fluctuation spectroscopy (fcs_all.py, fcs_calibrate.py): lambda -> kon c + gamma.
  3. Parameter variants per movie
        hmm     kon, gamma from the HMM likelihood
        fcs     lambda (simulator-calibrated) x occupancy p from the HMM mean bond number
        hybrid  geometric mean of hmm and fcs
     D_anchor = D1 / alpha (HMM; D_n = D_anchor / (n + beta), beta = 1/alpha - 1).
     koff/kdig: motion only gives gamma = koff + kdig. Depletion clock (lambda and landing drift over
     the movie) is reported but does not track kdig on the examples, so kdig is not identified;
     variants "test" (kdig = gamma/2 only when landing rate and lambda both drift down significantly,
     else 0), "split" (always gamma/2) and "zero" (submitted) are scored.
  4. n_binders: data movies from conditions.csv; test movies by full-data likelihood of the N = 6
     and N = 18 fits plus a plausibility check of the N = 18 mobility law (alpha_18 >= 0.55), validated
     on 23 data movies with known N.
  5. Bonds: mixture posterior (src/decode_mixture.py: per-track D scale
     x rate multipliers) with the chosen parameters; posterior median (minimises MAE) and mode
     (maximises exact share) both scored on examples_bonds.
Outputs: results/submission/{params_data.csv, params_test.csv, bonds/<movie>.parquet},
results/scores_params.csv, results/scores_bonds.csv, results/n_choice.csv, results/params_variants.csv
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from bondhmm import Model, Movie  # noqa: E402
from decode_mixture import decode_mixture  # noqa: E402
from fcs import occupancy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(__import__("os").environ.get("BONDKIN_DATA", ROOT / "data/public"))  # organiser data (Zenodo 24957323)
RES = ROOT / "results"
DATA = DATA_ROOT
PY = sys.executable
SUB = RES / "submission"
CHOSEN_RATES = "hmm"      # set after comparing variants on examples_kinetics (scores_params.csv)
CHOSEN_KDIG = "zero"      # kdig not identified: the depletion-clock test ("test") flags the wrong movie on
                          # examples_kinetics (scores_params.csv), so kdig = 0, koff = gamma is submitted
DECODE_DIR = "decoded_v2"  # versioned: mixture decoder (7 D scales x 2 rate multipliers)
KDIG_FLOOR = 0.0
ALPHA18_MIN = 0.55  # set on data movies with known N (results/n_choice.csv)
CHOSEN_DECODER = "median"


def fitjson(mid, N):
    f = RES / "fits" / f"{mid}_N{N}_alpha.json"
    return json.loads(f.read_text()) if f.exists() else None


def movie_obj(s, mid):
    mv = pd.read_csv(DATA / s / "movies.csv").set_index("movie_id").loc[mid]
    df = pd.read_parquet(DATA / s / "tracks" / f"{mid}.parquet")
    return Movie(df, float(mv.dt_s), int(mv.n_frames))


def model_from(f):
    m = Model(f["N"], "alpha", hetero=True)
    m.th = np.array(f["theta"])
    m.p = m.unpack(m.th)
    return m


def full_ll(a):
    s, mid, N = a
    f = fitjson(mid, N)
    m = model_from(f)
    return dict(movie_id=mid, N=N, ll_full=m.loglik(m.th, movie_obj(s, mid)))


def choose_N(procs):
    """Full-data log-likelihood of N = 6 vs N = 18 fits wherever both exist."""
    movies = pd.concat([pd.read_csv(DATA / s / "movies.csv").assign(set=s) for s in ("data", "test")])
    jobs = [(r.set, r.movie_id, N) for r in movies.itertuples() for N in (6, 18)
            if fitjson(r.movie_id, 6) and fitjson(r.movie_id, 18)]
    with Pool(procs) as pool:
        L = pd.DataFrame(pool.map(full_ll, jobs))
    if L.empty:
        return pd.DataFrame(columns=["movie_id", "N_choice"])
    W = L.pivot(index="movie_id", columns="N", values="ll_full").rename(columns={6: "ll6", 18: "ll18"})
    # N = 18 only if it fits better AND its mobility law stays physical (alpha_18 >= ALPHA18_MIN): saturated
    # N = 6 movies (C08, 6x LPS) can mimic N = 18 with an implausibly flat ladder (alpha_18 0.29-0.50)
    W["alpha18"] = [fitjson(m, 18)["alpha"] for m in W.index]
    W["N_choice"] = np.where((W.ll18 > W.ll6) & (W.alpha18 >= ALPHA18_MIN), 18, 6)
    W["N_choice_ll_only"] = np.where(W.ll18 > W.ll6, 18, 6)
    W = W.reset_index().merge(movies[["movie_id", "set", "condition_id"]], on="movie_id")
    cond = pd.read_csv(DATA / "conditions.csv").set_index("condition_id")
    W["N_true"] = W.condition_id.map(cond.max_multivalency)
    W.to_csv(RES / "n_choice.csv", index=False)
    return W


def decode(a):
    """Posterior median / mode bond traces with the chosen parameters (kon, gamma overridden)."""
    s, mid, N, kon, gamma, out = a
    f = fitjson(mid, N)
    m = model_from(f)
    if kon is not None:
        m.p["kon"], m.p["gamma"] = kon, gamma
    mv = movie_obj(s, mid)
    post = decode_mixture(m, mv)
    cdf = np.cumsum(post, 1)
    med = (cdf < 0.5).sum(1) + 1
    mode = post.argmax(1) + 1
    d = pd.DataFrame(dict(track_id=mv.df.track_id.to_numpy(), frame=mv.frame,
                          median=med.astype(np.int8), mode=mode.astype(np.int8)))
    d.to_parquet(out, index=False)
    return mid


def score_py(kind, *args):
    r = subprocess.run([PY, "-I", str(DATA / "score.py"), kind, *map(str, args)], capture_output=True, text=True)
    return r.stdout


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-fits", action="store_true")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    if a.run_fits or not (RES / "fits").exists():
        subprocess.run([PY, "-I", str(ROOT / "src/fit_all.py"), "--testN", "6"], check=True)
    if a.run_fits or not (RES / "fcs_movies.csv").exists():
        subprocess.run([PY, "-I", str(ROOT / "src/fcs_all.py")], check=True)
    if a.run_fits or not (RES / "fcs_calibration.json").exists():
        subprocess.run([PY, "-I", str(ROOT / "src/fcs_calibrate.py")], check=True)

    cal = json.loads((RES / "fcs_calibration.json").read_text())
    fcs = pd.read_csv(RES / "fcs_movies.csv").set_index("movie_id")
    cond = pd.read_csv(DATA / "conditions.csv").set_index("condition_id")
    NC = choose_N(a.procs).set_index("movie_id")

    # ---------------------------------------------------------------- parameter variants
    rows = []
    for s in ("examples_bonds", "examples_kinetics", "data", "test"):
        for r in pd.read_csv(DATA / s / "movies.csv").itertuples():
            if s == "test":
                N = int(NC.N_choice.get(r.movie_id, 6)) if r.movie_id in NC.index else 6
            else:
                N = int(cond.loc[r.condition_id, "max_multivalency"])
            f = fitjson(r.movie_id, N)
            if f is None:
                raise FileNotFoundError(f"missing fit {r.movie_id} N={N}: run fit_all.py")
            b = pd.read_parquet(RES / "bonds" / f"{r.movie_id}_N{N}.parquet")
            p = occupancy(float(b.bonds_mean.mean()), N)
            lam = float(np.exp((np.log(fcs.loc[r.movie_id, "lam_raw"]) - cal["a"] - cal["c"] * p) / cal["b"]))
            cmean = float(np.mean(f["c"]))
            kon_f = lam * p / cmean  # kon at c = 1, using the HMM c(t) profile
            rows.append(dict(set=s, movie_id=r.movie_id, N=N, D_anchor=f["D1"] / f["alpha"],
                             kon_hmm=f["kon"], gamma_hmm=f["gamma"], kon_fcs=kon_f, gamma_fcs=lam * (1 - p),
                             kon_hybrid=np.sqrt(f["kon"] * kon_f), gamma_hybrid=np.sqrt(f["gamma"] * lam * (1 - p)),
                             lam_cal=lam, p_occ=p, land_drift_z=fcs.loc[r.movie_id, "land_drift_z"],
                             lam_ratio_w2_w0=fcs.loc[r.movie_id, "lam_ratio_w2_w0"]))
    V = pd.DataFrame(rows)
    V.to_csv(RES / "params_variants.csv", index=False)

    # depletion clock: both the landing rate and lambda fall over the movie (significant drift)
    V["depletion_flag"] = (V.land_drift_z < -2) & (V.lam_ratio_w2_w0 < 0.85)

    def params_table(g, rates, kdig):
        kon, gam = g[f"kon_{rates}"], g[f"gamma_{rates}"]
        if kdig == "split":
            kd = gam / 2
        elif kdig == "test":
            kd = np.where(g.depletion_flag, gam / 2, KDIG_FLOOR)
        else:
            kd = 0.0 * gam
        return pd.DataFrame(dict(movie_id=g.movie_id, kon=kon, koff=gam - kd, kdig=kd, D_anchor=g.D_anchor,
                                 n_binders=g.N))

    # ---------------------------------------------------------------- score params on examples_kinetics
    ans = pd.read_csv(DATA / "examples_kinetics/kinetics.csv").assign(n_binders=6)
    ans_f = RES / "answers_examples_kinetics.csv"
    ans.to_csv(ans_f, index=False)
    srows = []
    for rates in ("hmm", "fcs", "hybrid"):
        for kdig in ("test", "split", "zero"):
            t = params_table(V[V.set == "examples_kinetics"], rates, kdig)
            fo = RES / f"tmp_params_{rates}_{kdig}.csv"
            t.to_csv(fo, index=False)
            out = score_py("params", ans_f, fo)
            lines = [l for l in out.splitlines() if l.strip()]
            hdr, val = lines[-2].split(), lines[-1].split()
            srows.append(dict(rates=rates, kdig=kdig, **dict(zip(hdr, val))))
            fo.unlink()
    SP = pd.DataFrame(srows)
    SP.to_csv(RES / "scores_params.csv", index=False)
    print(SP.to_string())

    # ---------------------------------------------------------------- decode bonds and score on examples_bonds
    tmp = RES / DECODE_DIR
    tmp.mkdir(exist_ok=True)
    jobs = []
    for r in V.itertuples():
        if r.set == "examples_kinetics":
            continue
        variants = ["hmm", "fcs"] if r.set == "examples_bonds" else [CHOSEN_RATES]
        for v in variants:
            kon = None if v == "hmm" else getattr(r, f"kon_{v}")
            gam = None if v == "hmm" else getattr(r, f"gamma_{v}")
            out = tmp / f"{r.movie_id}_N{r.N}_{v}.parquet"
            if not out.exists():
                jobs.append((r.set, r.movie_id, r.N, kon, gam, out))
    with Pool(a.procs) as pool:
        for mid in pool.imap_unordered(decode, jobs):
            pass
    brows = []
    for v in ("hmm", "fcs"):
        for dec in ("median", "mode"):
            d = RES / f"tmp_bonds_{v}_{dec}"
            d.mkdir(exist_ok=True)
            for mid in V[V.set == "examples_bonds"].movie_id:
                x = pd.read_parquet(tmp / f"{mid}_N6_{v}.parquet")
                x.rename(columns={dec: "bonds"})[["track_id", "frame", "bonds"]].to_parquet(d / f"{mid}.parquet")
            out = score_py("bonds", DATA / "examples_bonds/tracks", d)
            line = [l for l in out.splitlines() if l.startswith("all")][0]
            ex = float(line.split("share exact")[1].split()[0])
            mae = float(line.split("mean abs error")[1].split()[0])
            brows.append(dict(rates=v, decoder=dec, share_exact=ex, mean_abs_err=mae))
            for p in d.iterdir():
                p.unlink()
            d.rmdir()
    SB = pd.DataFrame(brows)
    SB.to_csv(RES / "scores_bonds.csv", index=False)
    print(SB.to_string())

    # ---------------------------------------------------------------- submission
    (SUB / "bonds").mkdir(parents=True, exist_ok=True)
    for s in ("data", "test"):
        g = V[V.set == s]
        t = params_table(g, CHOSEN_RATES, CHOSEN_KDIG)
        order = pd.read_csv(DATA / s / "movies.csv").movie_id
        t = t.set_index("movie_id").reindex(order).reset_index()
        num = t[["kon", "koff", "kdig", "D_anchor"]].to_numpy(float)
        assert np.isfinite(num).all() and (num >= 0).all() and t.n_binders.isin([6, 18]).all(), f"bad params {s}"
        t.to_csv(SUB / f"params_{s}.csv", index=False)
        for mid in g.movie_id:
            tr = pd.read_parquet(DATA / s / "tracks" / f"{mid}.parquet", columns=["track_id", "frame"])
            x = pd.read_parquet(tmp / f"{mid}_N{int(g.set_index('movie_id').N[mid])}_{CHOSEN_RATES}.parquet")
            x = x.rename(columns={CHOSEN_DECODER: "bonds"})[["track_id", "frame", "bonds"]]
            Nm = int(g.set_index("movie_id").N[mid])
            assert len(x) == len(tr) and not x.duplicated(["track_id", "frame"]).any(), mid
            assert len(tr.merge(x, on=["track_id", "frame"])) == len(tr), mid
            assert x.bonds.between(1, Nm).all(), mid
            x.to_parquet(SUB / "bonds" / f"{mid}.parquet", index=False)
    if len(NC):
        k = NC[NC.set == "data"]
        print("N choice on data movies with known N:", (k.N_choice == k.N_true).mean(),
              "(likelihood only:", (k.N_choice_ll_only == k.N_true).mean(), ")", len(k))
    print("submission written to", SUB)
