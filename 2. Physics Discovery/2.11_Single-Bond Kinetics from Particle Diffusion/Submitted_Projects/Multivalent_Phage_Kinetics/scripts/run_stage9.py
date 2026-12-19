"""Stage 9 - neural emission model (BiLSTM / TCN) with CT-HMM decoding, LOMO on the labelled movies.

    .venv/Scripts/python scripts/run_stage9.py [--quick]

1. Simulated pre-training set (N = 6, dt = 1 s, randomised kon, kloss, D_anchor, sigma, heterogeneity),
   labels from the simulator.
2. Main model: BiLSTM pre-trained on simulations; for each held-out labelled movie, fine-tuned on the other two.
   Comparisons: simulation-only, real-only (from scratch on the two other movies), simulation + fine-tune.
3. Decoding of each held-out movie: neural only (argmax), neural + CT-HMM transitions/prior/survival,
   product of experts (neural x physical emission) - always with the label-free Stage-3 heterogeneous
   CT-HMM parameters of that movie - and the physical CT-HMM alone (reference).
4. Ablations (sim + fine-tune pipeline): drop feature groups, absolute (un-normalised) units, TCN.
Outputs: results/stage9/*.csv, figures/stage9/s9_*.png
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from phagekin import baselines as bl
from phagekin import neural as nn_
from phagekin.config import FIGURES, RESULTS
from phagekin.hmm import CTParams, MovieData
from phagekin.io import load_movies, load_tracks
from phagekin.metrics import event_metrics, hard_metrics, prob_metrics
from phagekin.simulate import SimParams, simulate_movie

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--out", default="stage9")
ap.add_argument("--only", nargs="*", default=None)
args = ap.parse_args()
torch.set_num_threads(args.threads)

OUT = RESULTS / args.out; FIG = FIGURES / "stage9"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
N, NB, DELTA = 6, 12, 0.239
N_SIM = 2 if args.quick else 14
EP_PRE, EP_FT, EP_SCR = (1, 1, 1) if args.quick else (6, 3, 8)
ALL = ("step", "multiscale", "localmsd", "context")
log_f = open(OUT / "run.log", "a")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); log_f.write(s + "\n"); log_f.flush()


def prep(df, dt, n_frames):
    md = MovieData(df, dt, n_frames, NB)
    _, A = bl.ladder(md, N, DELTA, calib=1.0)           # label-free scale (no calibration factor)
    return dict(md=md, A=A, sig2=nn_.sigma2_cve(md.df), y=md.df["bonds"].to_numpy() if "bonds" in md.df else None)


# ---------------------------------------------------------------------------------------- data
t0 = time.time()
rng = np.random.default_rng(9)
sims = []
for i in range(N_SIM):
    sp = SimParams(N=N, kon=float(10 ** rng.uniform(np.log10(0.005), np.log10(0.022))),
                   koff=float(10 ** rng.uniform(np.log10(0.003), np.log10(0.02))),
                   D_anchor=float(rng.uniform(0.35, 0.75)), delta=float(rng.uniform(0.18, 0.3)),
                   sigma_loc=float(rng.uniform(0.015, 0.06)), p_missing=0.03, het=0.2,
                   het_D=float(rng.uniform(0.1, 0.3)), arrival0=float(rng.uniform(0.04, 0.07)), seed=9000 + i)
    df, _ = simulate_movie(sp)
    sims.append(prep(df, sp.dt, int(round(sp.movie_s / sp.dt))))
log(f"{N_SIM} simulated movies, {sum(len(s['md'].df) for s in sims)} rows ({time.time() - t0:.0f}s)")

movies = load_movies("examples_bonds")
real = {}
for _, mv in movies.iterrows():
    m = mv["movie_id"]
    real[m] = prep(load_tracks("examples_bonds", m), float(mv["dt_s"]), int(mv["n_frames"]))
    pj = json.load(open(RESULTS / "stage3" / f"params_het_{m}.json"))
    real[m]["p"] = CTParams(N=N, dt=float(mv["dt_s"]), A=pj["A"], delta=pj["delta"], sig2=pj["sig2"], u=np.array(pj["u"]),
                            kloss=pj["kloss"], s_grid=np.array(pj["s_grid"]), s_prior=np.array(pj["s_prior"]))
    pred = pd.read_parquet(RESULTS / "stage3" / f"pred_{m}.parquet")
    pred = pred.set_index(["track_id", "frame"]).loc[list(zip(real[m]["md"].df["track_id"], real[m]["md"].df["frame"]))]
    real[m]["phys_post"] = pred[[f"hetpost_k{k}" for k in range(1, N + 1)]].to_numpy()
log("labelled movies:", list(real))


def feats(d, use, normalise):
    return nn_.features(d["md"], d["A"], d["sig2"], use=use, normalise=normalise)[0]


def evaluate(m, post, name, extra):
    d = real[m]; y = d["y"]; md = d["md"]
    kp = post.argmax(1) + 1
    h = hard_metrics(kp, y, N); e = event_metrics(md.df["track_id"].to_numpy(), md.df["frame"].to_numpy(), kp, y)
    pm = prob_metrics(post, y)
    return dict(movie_id=m, method=name, **extra, exact_acc=h["exact_acc"], mae=h["mae"], within1=h["within1"],
                macro_f1=h["macro_f1"], gain_f1=e["gain_f1"], loss_f1=e["loss_f1"], nll=pm["nll"], ece=pm["ece"],
                n=len(y))


LAMBDAS = (0.0, 0.05, 0.1, 0.2, 0.35, 0.6, 1.0)


def choose_lambda(inner, pi, physical):
    """Nested choice of the tempering exponent: inner = {movie o: (model fine-tuned WITHOUT o, X, md, y, p)},
    i.e. every candidate is scored on a movie its network never saw (lambda = 0 is the pure physical model)."""
    acc_l = {}
    for lam in LAMBDAS:
        if lam == 0 and not physical:
            continue
        hit = tot = 0
        for o, (model, X, md, y, p) in inner.items():
            lp = nn_.predict(model, X, md)
            g = nn_.hybrid_posterior(md, p, lam * (lp - np.log(pi)[None, :]), physical=physical)
            hit += int(np.sum(g.argmax(1) + 1 == y)); tot += len(y)
        acc_l[lam] = round(hit / tot, 4)
    return max(acc_l, key=acc_l.get), acc_l


def run_pipeline(use=ALL, normalise=True, kind="bilstm", tag="main", decode=True, scratch=True):
    """Pre-train on simulations, LOMO fine-tune, decode. Returns metric rows."""
    rows = []
    Xs = [feats(s, use, normalise) for s in sims]
    std = nn_.Standardiser().fit(np.concatenate(Xs))
    sim_sets = [nn_.chunks(std(X), s["y"], s["md"]) for X, s in zip(Xs, sims)]
    pi_sim = np.bincount(np.concatenate([s["y"] for s in sims]) - 1, minlength=N) / sum(len(s["y"]) for s in sims)
    log(f"[{tag}] pre-training {kind} on {sum(len(s[0]) for s in sim_sets)} chunks, {Xs[0].shape[1]} features")
    torch.manual_seed(0)
    base = nn_.build_model(kind, Xs[0].shape[1], N)
    mpath = OUT / f"model_{tag}_sim.pt"
    if mpath.exists():                                   # same seeds -> same simulations and standardiser
        base.load_state_dict(torch.load(mpath)); log(f"[{tag}] loaded pre-trained {mpath.name}")
    else:
        nn_.train(base, sim_sets, epochs=EP_PRE, lr=2e-3, log=log)
        torch.save(base.state_dict(), mpath)
    Xr = {m: std(feats(real[m], use, normalise)) for m in real}
    # track subsamples of each labelled movie for choosing lambda (only ever used as *training* movies)
    sub = {}
    for o in real:
        r_ = np.random.default_rng(3)
        take = r_.choice(len(real[o]["md"].lengths), size=min(250, len(real[o]["md"].lengths)), replace=False)
        mdo = real[o]["md"].subset(take)
        d_ = dict(md=mdo, A=real[o]["A"], sig2=real[o]["sig2"])
        sub[o] = (std(feats(d_, use, normalise)), mdo, mdo.df["bonds"].to_numpy(), real[o]["p"])
    for m in real:
        others = [o for o in real if o != m]
        ft_sets = [nn_.chunks(Xr[o], real[o]["y"], real[o]["md"]) for o in others]
        pi_real = np.bincount(np.concatenate([real[o]["y"] for o in others]) - 1, minlength=N)
        pi_real = pi_real / pi_real.sum()
        variants = {"sim only": (base, pi_sim)}
        ft = nn_.build_model(kind, Xs[0].shape[1], N); ft.load_state_dict(base.state_dict())
        log(f"[{tag}] fine-tune for held-out {m}")
        nn_.train(ft, ft_sets, epochs=EP_FT, lr=5e-4, log=log, seed=1)
        variants["sim + fine-tune"] = (ft, pi_real)
        if scratch:
            sc = nn_.build_model(kind, Xs[0].shape[1], N)
            log(f"[{tag}] real-only for held-out {m}")
            nn_.train(sc, ft_sets, epochs=EP_SCR, lr=2e-3, log=log, seed=2)
            variants["real only"] = (sc, pi_real)
        for vname, (model, pi) in variants.items():
            lp = nn_.predict(model, Xr[m], real[m]["md"])
            rows.append(evaluate(m, np.exp(lp), "neural only", dict(tag=tag, training=vname)))
            if decode and vname == "sim + fine-tune":
                inner = {}
                for o in others:                         # fine-tune on the other training movie only
                    (o2,) = [q for q in others if q != o]
                    mi = nn_.build_model(kind, Xs[0].shape[1], N); mi.load_state_dict(base.state_dict())
                    log(f"[{tag}] inner fine-tune on {o2} (to score lambda on {o})")
                    nn_.train(mi, [nn_.chunks(Xr[o2], real[o2]["y"], real[o2]["md"])], epochs=EP_FT, lr=5e-4, log=log, seed=1)
                    inner[o] = (mi,) + tuple(sub[o])
                for physical, name in ((False, "neural + CT transitions"), (True, "neural x physical (PoE)")):
                    lam, accs = choose_lambda(inner, pi, physical)
                    log(f"[{tag}] {m} {name}: nested lambda scores {accs} -> {lam}")
                    g = nn_.hybrid_posterior(real[m]["md"], real[m]["p"], lam * (lp - np.log(pi)[None, :]),
                                             physical=physical)
                    rows.append(evaluate(m, g, name, dict(tag=tag, training=vname, lam=lam)))
                    if physical:
                        np.save(OUT / f"post_poe_{tag.replace(' ', '_')}_{m}.npy", g.astype(np.float32))
            log(f"[{tag}] {m} {vname}: " + ", ".join(f"{r['method']} {r['exact_acc']:.3f}" for r in rows
                                                     if r["training"] == vname and r["movie_id"] == m))
        if tag == "main":
            rows.append(evaluate(m, real[m]["phys_post"], "physical CT-HMM het", dict(tag=tag, training="none (EM)")))
    return rows


fn = OUT / "lomo_results.csv"
res = pd.read_csv(fn) if fn.exists() else pd.DataFrame(columns=["tag"])
jobs = [("main", dict()),
        ("local MLP emission", dict(use=("local",), kind="mlp", scratch=False)),
        ("no multiscale", dict(use=("step", "localmsd", "context"), scratch=False, decode=False)),
        ("no local MSD", dict(use=("step", "multiscale", "context"), scratch=False, decode=False)),
        ("no context", dict(use=("step", "multiscale", "localmsd"), scratch=False, decode=False)),
        ("step only", dict(use=("step",), scratch=False, decode=False)),
        ("absolute units", dict(normalise=False, scratch=False, decode=False)),
        ("TCN", dict(kind="tcn", scratch=False, decode=False))]
for tag, kw in jobs:
    if (res["tag"] == tag).any() or (args.only is not None and tag not in args.only):
        continue
    t1 = time.time()
    rows = run_pipeline(tag=tag, **kw)
    res = pd.concat([res, pd.DataFrame(rows)], ignore_index=True)
    res.to_csv(fn, index=False)
    log(f"[{tag}] done in {time.time() - t1:.0f}s")

pd.set_option("display.width", 250)
summ = res.groupby(["tag", "training", "method"], sort=False)[["exact_acc", "mae", "within1", "macro_f1", "gain_f1",
                                                                "loss_f1", "nll", "ece"]].mean().round(3)
summ.to_csv(OUT / "lomo_summary.csv")
log(summ.to_string())
