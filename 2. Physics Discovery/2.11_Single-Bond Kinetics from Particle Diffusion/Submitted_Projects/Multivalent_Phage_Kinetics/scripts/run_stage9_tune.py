"""Stage 9b - lightweight tuning of the neural/statistical emission models with NESTED leave-one-movie-out.

    .venv/Scripts/python scripts/run_stage9_tune.py logreg          # multinomial logistic regression
    .venv/Scripts/python scripts/run_stage9_tune.py bilstm          # small BiLSTM hyper-parameter grid

With only three labelled movies every choice (regularisation C, hidden size, learning rate, epochs, and the
tempering lambda of the product-of-experts decoding) is made inside the two training movies (train on one,
score on the other, both ways); the held-out movie is used once, for the final number.
Outputs: results/stage9/tune_<model>.csv
"""
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from phagekin import baselines as bl
from phagekin import neural as nn_
from phagekin.config import RESULTS
from phagekin.hmm import CTParams, MovieData
from phagekin.io import load_movies, load_tracks
from phagekin.metrics import hard_metrics, prob_metrics

parts = set(sys.argv[1:]) or {"logreg"}
OUT = RESULTS / "stage9"; OUT.mkdir(parents=True, exist_ok=True)
N, NB, DELTA = 6, 12, 0.239
ALL = ("step", "multiscale", "localmsd", "context")
LAMBDAS = (0.0, 0.05, 0.1, 0.2, 0.35, 0.6, 1.0)
log_f = open(OUT / "tune.log", "a")


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log_f.write(s + "\n"); log_f.flush()


real = {}
for _, mv in load_movies("examples_bonds").iterrows():
    m = mv["movie_id"]
    md = MovieData(load_tracks("examples_bonds", m), float(mv["dt_s"]), int(mv["n_frames"]), NB)
    _, A = bl.ladder(md, N, DELTA, calib=1.0)
    pj = json.load(open(RESULTS / "stage3" / f"params_het_{m}.json"))
    p = CTParams(N=N, dt=float(mv["dt_s"]), A=pj["A"], delta=pj["delta"], sig2=pj["sig2"], u=np.array(pj["u"]),
                 kloss=pj["kloss"], s_grid=np.array(pj["s_grid"]), s_prior=np.array(pj["s_prior"]))
    real[m] = dict(md=md, A=A, sig2=nn_.sigma2_cve(md.df), y=md.df["bonds"].to_numpy(), p=p)
    rng = np.random.default_rng(3)
    take = rng.choice(len(md.lengths), size=min(250, len(md.lengths)), replace=False)
    real[m]["sub_md"] = md.subset(take)
MOV = list(real)


def neighbour_stack(X, md, cols, offs=(1, 2, 3, 5)):
    """Append features of neighbouring rows (clipped at track ends) so a per-row model sees local context."""
    tid = np.repeat(np.arange(len(md.lengths)), md.lengths)
    st = md.starts[tid]; en = st + md.lengths[tid] - 1
    i = np.arange(len(X)); out = [X]
    for o in offs:
        out += [X[np.clip(i - o, st, en)][:, cols], X[np.clip(i + o, st, en)][:, cols]]
    return np.hstack(out)


def feats(m, sub=False):
    md = real[m]["sub_md"] if sub else real[m]["md"]
    X, cols = nn_.features(md, real[m]["A"], real[m]["sig2"], use=ALL)
    return neighbour_stack(X, md, [cols.index(c) for c in ("lin", "lout", "ms4", "lm1")]), md


Xfull = {m: feats(m) for m in MOV}
Xsub = {m: feats(m, sub=True) for m in MOV}


def acc_of(post, y):
    return float(np.mean(post.argmax(1) + 1 == y))


def poe_acc(logp, pi, m, lam, sub=True):
    md = real[m]["sub_md"] if sub else real[m]["md"]
    y = md.df["bonds"].to_numpy()
    g = nn_.hybrid_posterior(md, real[m]["p"], lam * (logp - np.log(pi)[None, :]), physical=True)
    return acc_of(g, y), g


def report(m, name, post, extra):
    y = real[m]["y"]; h = hard_metrics(post.argmax(1) + 1, y, N); pm = prob_metrics(post, y)
    return dict(movie_id=m, model=name, **extra, exact_acc=h["exact_acc"], mae=h["mae"], within1=h["within1"],
                macro_f1=h["macro_f1"], nll=pm["nll"], ece=pm["ece"])


# ============================================================================== logistic regression
if "logreg" in parts:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    CS = (0.001, 0.01, 0.1, 1.0)
    MAXR = 150_000
    rows = []

    def fit_lr(train_ms, C):
        X = np.vstack([Xfull[o][0] for o in train_ms]); y = np.concatenate([real[o]["y"] for o in train_ms])
        r = np.random.default_rng(0); idx = r.choice(len(y), size=min(MAXR, len(y)), replace=False)
        mdl = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=400))
        mdl.fit(X[idx], y[idx])
        return mdl, np.bincount(y - 1, minlength=N) / len(y)

    def logp_of(mdl, X):
        lp = np.full((len(X), N), -30.0)
        lp[:, mdl.classes_ - 1] = np.log(np.clip(mdl.predict_proba(X), 1e-12, 1))
        return lp

    for m in MOV:
        t0 = time.time()
        others = [o for o in MOV if o != m]
        # inner: train on one training movie, score on the other (both directions)
        inner = {}
        for C in CS:
            s_acc = []
            for a, b in [(others[0], others[1]), (others[1], others[0])]:
                mdl, pi = fit_lr([a], C)
                s_acc.append(acc_of(np.exp(logp_of(mdl, Xfull[b][0])), real[b]["y"]))
            inner[C] = float(np.mean(s_acc))
        C_best = max(CS, key=inner.get)
        s_poe = {lam: [] for lam in LAMBDAS}                 # lambda chosen for the selected C only
        for a, b in [(others[0], others[1]), (others[1], others[0])]:
            mdl, pi = fit_lr([a], C_best)
            lps = logp_of(mdl, Xsub[b][0])
            for lam in LAMBDAS:
                s_poe[lam].append(poe_acc(lps, pi, b, lam)[0])
        s_poe = {lam: float(np.mean(v)) for lam, v in s_poe.items()}
        lam_best = max(s_poe, key=s_poe.get); C_poe = C_best
        log(f"[logreg] held-out {m}: inner acc by C {inner}; inner PoE by lambda {s_poe}")
        mdl, pi = fit_lr(others, C_best)
        lp = logp_of(mdl, Xfull[m][0])
        rows.append(report(m, "logreg only", np.exp(lp), dict(C=C_best)))
        mdl2, pi2 = (mdl, pi) if C_poe == C_best else fit_lr(others, C_poe)
        lp2 = lp if C_poe == C_best else logp_of(mdl2, Xfull[m][0])
        _, g = poe_acc(lp2, pi2, m, lam_best, sub=False)
        rows.append(report(m, "logreg x physical (PoE)", g, dict(C=C_poe, lam=lam_best)))
        log(f"[logreg] {m}: C={C_best} acc {rows[-2]['exact_acc']:.4f}; PoE C={C_poe} lambda={lam_best} "
            f"acc {rows[-1]['exact_acc']:.4f} ({time.time() - t0:.0f}s)")
        pd.DataFrame(rows).to_csv(OUT / "tune_logreg.csv", index=False)

# ============================================================================== BiLSTM grid
if "bilstm" in parts:
    import torch
    torch.set_num_threads(4)
    from phagekin.simulate import SimParams, simulate_movie
    GRID = list(itertools.product((32, 64, 128), (2e-4, 1e-3), (2, 5)))   # hidden, fine-tune lr, fine-tune epochs
    fn = OUT / "tune_bilstm.csv"
    rows = pd.read_csv(fn).to_dict("records") if fn.exists() else []
    Xr = {m: nn_.features(real[m]["md"], real[m]["A"], real[m]["sig2"], use=ALL)[0] for m in MOV}
    # same simulated pre-training set as run_stage9.py (same seeds)
    rng = np.random.default_rng(9); sims = []
    for i in range(14):
        sp = SimParams(N=N, kon=float(10 ** rng.uniform(np.log10(0.005), np.log10(0.022))),
                       koff=float(10 ** rng.uniform(np.log10(0.003), np.log10(0.02))),
                       D_anchor=float(rng.uniform(0.35, 0.75)), delta=float(rng.uniform(0.18, 0.3)),
                       sigma_loc=float(rng.uniform(0.015, 0.06)), p_missing=0.03, het=0.2,
                       het_D=float(rng.uniform(0.1, 0.3)), arrival0=float(rng.uniform(0.04, 0.07)), seed=9000 + i)
        df, _ = simulate_movie(sp)
        md = MovieData(df, sp.dt, int(round(sp.movie_s / sp.dt)), NB)
        _, A = bl.ladder(md, N, DELTA, calib=1.0)
        sims.append((nn_.features(md, A, nn_.sigma2_cve(md.df), use=ALL)[0], md.df["bonds"].to_numpy(), md))
    std = nn_.Standardiser().fit(np.concatenate([s[0] for s in sims]))
    sim_sets = [nn_.chunks(std(X), y, md) for X, y, md in sims]
    pre = {}
    for H in (32, 64, 128):                              # one pre-trained network per width
        path = OUT / f"model_tune_h{H}_sim.pt"
        net = nn_.build_model("bilstm", sims[0][0].shape[1], N, hidden=H)
        if path.exists():
            net.load_state_dict(torch.load(path))
        else:
            log(f"[bilstm] pre-training hidden={H}"); torch.manual_seed(0)
            nn_.train(net, sim_sets, epochs=4, lr=2e-3, log=log); torch.save(net.state_dict(), path)
        pre[H] = net
    Xs = {m: std(Xr[m]) for m in MOV}

    def finetune(H, lr, ep, train_ms):
        net = nn_.build_model("bilstm", Xs[MOV[0]].shape[1], N, hidden=H); net.load_state_dict(pre[H].state_dict())
        nn_.train(net, [nn_.chunks(Xs[o], real[o]["y"], real[o]["md"]) for o in train_ms], epochs=ep, lr=lr,
                  log=lambda *a: None, seed=1)
        return net

    done = {r["movie_id"] for r in rows}
    for m in MOV:
        if m in done:
            continue
        others = [o for o in MOV if o != m]; t0 = time.time()
        score = {}
        for H, lr, ep in GRID:
            accs = []
            for a, b in [(others[0], others[1]), (others[1], others[0])]:
                net = finetune(H, lr, ep, [a])
                accs.append(acc_of(np.exp(nn_.predict(net, Xs[b], real[b]["md"])), real[b]["y"]))
            score[(H, lr, ep)] = float(np.mean(accs))
            log(f"[bilstm] held-out {m} H={H} lr={lr} ep={ep}: inner acc {score[(H, lr, ep)]:.4f}")
        H, lr, ep = max(score, key=score.get)
        net = finetune(H, lr, ep, others)
        post = np.exp(nn_.predict(net, Xs[m], real[m]["md"]))
        rows.append(report(m, "BiLSTM tuned (neural only)", post, dict(hidden=H, lr=lr, epochs=ep,
                                                                       inner_acc=score[(H, lr, ep)])))
        log(f"[bilstm] {m}: chose H={H} lr={lr} ep={ep} -> held-out acc {rows[-1]['exact_acc']:.4f} ({time.time() - t0:.0f}s)")
        pd.DataFrame(rows).to_csv(fn, index=False)
