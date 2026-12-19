"""Stage 9 - neural emission model for bond number, optionally decoded with the physical CT-HMM.

Features (per observation row, computed within tracks; lengths in units of the movie mobility so that a
model trained on one movie transfers to another):
    step      log dr2_in/(4 A dt_in), log dr2_out/(4 A dt_out), frame gaps in/out
    multiscale log |r(t+L/2) - r(t-L/2)|^2 / (4 A L dt) for L = 2, 4, 8, 16, 32 (clipped at track ends)
    local MSD rolling (11-row) mean of lag-1 and lag-2 squared displacements -> log m1, slope m2 - m1,
              intercept 2 m1 - m2 (normalised)
    context   relative movie time, log dt, sigma^2/(A dt), first/last-row flags, position in track,
              log track length
A (= D_anchor) and sigma^2 are estimated label-free per movie (first-step ladder, covariance estimator), so the
features never see labels. Groups can be switched off for ablations.

Models: BiLSTM (2 x 64, bidirectional) or a non-causal dilated TCN; per-row softmax over k = 1..N.

Hybrid decoding: p(x_t | k) proportional to p_nn(k | x_t) / pi(k) (scaled likelihood, pi = training label
frequencies) is fed to the CT-HMM engine as a node potential, either with the physical displacement emission
switched off (neural + CT transitions) or kept (product of experts), and integrated over the per-track
mobility multipliers exactly as the physical model does.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

GROUPS = {
    "step": ["lin", "lout", "gin", "gout"],
    "multiscale": [f"ms{L}" for L in (2, 4, 8, 16, 32)],
    "localmsd": ["lm1", "slope", "icpt"],
    "context": ["trel", "logdt", "snr", "first", "last", "pos", "loglen"],
    # short-range only (receptive field +-2 rows) for the local emission model used inside the HMM
    "local": ["lin", "lout", "gin", "gout", "ms2", "ms4", "snr", "logdt"],
}


def sigma2_cve(df):
    """Covariance (CVE) estimate of the per-axis localisation variance from consecutive steps."""
    d = df.sort_values(["track_id", "frame"], kind="mergesort")
    same = (d["track_id"].to_numpy()[1:] == d["track_id"].to_numpy()[:-1])
    dx = np.diff(d["x_um"].to_numpy()); dy = np.diff(d["y_um"].to_numpy())
    dx[~same] = np.nan; dy[~same] = np.nan
    c = np.nanmean(np.r_[dx[1:] * dx[:-1], dy[1:] * dy[:-1]])
    return float(max(-c, 1e-6))


def features(md, A, sig2, use=("step", "multiscale", "localmsd", "context"), normalise=True):
    """Return (n_rows, F) float32 features for MovieData md, in md.df row order."""
    df = md.df
    n = len(df); dt = md.dt
    x = df["x_um"].to_numpy(np.float64); y = df["y_um"].to_numpy(np.float64); f = df["frame"].to_numpy()
    tid_idx = np.repeat(np.arange(len(md.lengths)), md.lengths)
    st = md.starts[tid_idx]; en = st + md.lengths[tid_idx] - 1
    i = np.arange(n)
    scale = A if normalise else 0.25        # un-normalised ablation: absolute units with a fixed scale
    out = {}

    def lr(a, b):                           # normalised log squared displacement between rows a and b
        d2 = (x[b] - x[a]) ** 2 + (y[b] - y[a]) ** 2
        tau = np.maximum(f[b] - f[a], 1) * dt
        return np.log(d2 / (4 * scale * tau) + 1e-4).astype(np.float32), tau

    a = np.maximum(i - 1, st); b = np.minimum(i + 1, en)
    out["lin"], _ = lr(a, i); out["lin"][i == st] = 0
    out["lout"], _ = lr(i, b); out["lout"][i == en] = 0
    out["gin"] = np.where(i == st, 0, f - f[a] - 1).astype(np.float32)
    out["gout"] = np.where(i == en, 0, f[b] - f - 1).astype(np.float32)
    for L in (2, 4, 8, 16, 32):
        a = np.maximum(i - L // 2, st); b = np.minimum(i + L // 2, en)
        v, _ = lr(a, b)
        out[f"ms{L}"] = np.where(b > a, v, 0).astype(np.float32)
    # local MSD at lags 1 and 2 (rolling centred mean over 11 rows within tracks)
    d1 = np.zeros(n); d2 = np.zeros(n)
    nx = np.minimum(i + 1, en); nx2 = np.minimum(i + 2, en)
    d1 = np.where(nx > i, ((x[nx] - x) ** 2 + (y[nx] - y) ** 2) / np.maximum(f[nx] - f, 1), np.nan)
    d2 = np.where(nx2 > i + 1, ((x[nx2] - x) ** 2 + (y[nx2] - y) ** 2) / np.maximum(f[nx2] - f, 1) * 2, np.nan)
    m1 = _roll_track_mean(d1, md, 11); m2 = _roll_track_mean(d2, md, 11)
    norm = 4 * scale * dt
    m1n = m1 / norm; m2n = m2 / (2 * norm)              # both ~ D/A per unit lag
    out["lm1"] = np.log(np.nan_to_num(m1n, nan=1.0) + 1e-4).astype(np.float32)
    out["slope"] = np.nan_to_num(2 * m2n - m1n, nan=0.0).clip(-5, 5).astype(np.float32)   # increment per lag
    out["icpt"] = np.nan_to_num(2 * m1n - 2 * m2n, nan=0.0).clip(-5, 5).astype(np.float32)
    out["trel"] = (f / md.n_frames).astype(np.float32)
    out["logdt"] = np.full(n, np.log(dt), np.float32)
    out["snr"] = np.full(n, np.log(sig2 / (scale * dt)), np.float32)
    out["first"] = (i == st).astype(np.float32); out["last"] = (i == en).astype(np.float32)
    out["pos"] = ((i - st) / np.maximum(en - st, 1)).astype(np.float32)
    out["loglen"] = np.log(md.lengths[tid_idx]).astype(np.float32)
    cols = list(dict.fromkeys(c for g in use for c in GROUPS[g]))
    return np.stack([out[c] for c in cols], 1), cols


def _roll_track_mean(v, md, w):
    """Centred rolling nan-mean of v over w rows, not crossing track boundaries."""
    n = len(v)
    ok = np.isfinite(v)
    vv = np.where(ok, v, 0.0)
    cs = np.r_[0, np.cumsum(vv)]; cn = np.r_[0, np.cumsum(ok)]
    tid_idx = np.repeat(np.arange(len(md.lengths)), md.lengths)
    st = md.starts[tid_idx]; en = st + md.lengths[tid_idx]
    i = np.arange(n)
    lo = np.maximum(i - w // 2, st); hi = np.minimum(i + w // 2 + 1, en)
    s = cs[hi] - cs[lo]; c = cn[hi] - cn[lo]
    return np.where(c > 0, s / np.maximum(c, 1), np.nan)


# ------------------------------------------------------------------------------------------ torch
def _torch():
    import torch
    return torch


def build_model(kind, n_feat, N, hidden=64):
    torch = _torch(); nn = torch.nn

    class BiLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(n_feat, hidden)
            self.rnn = nn.LSTM(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
            self.out = nn.Linear(2 * hidden, N)

        def forward(self, x):
            h, _ = self.rnn(torch.relu(self.inp(x)))
            return self.out(h)

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Conv1d(n_feat, hidden, 1)
            self.blocks = nn.ModuleList([nn.Conv1d(hidden, hidden, 3, padding=d, dilation=d) for d in (1, 2, 4, 8, 16, 32)])
            self.norms = nn.ModuleList([nn.GroupNorm(1, hidden) for _ in range(6)])
            self.out = nn.Conv1d(hidden, N, 1)

        def forward(self, x):
            h = self.inp(x.transpose(1, 2))
            for c, g in zip(self.blocks, self.norms):
                h = h + torch.relu(g(c(h)))
            return self.out(h).transpose(1, 2)

    class MLP(nn.Module):                 # per-row emission network (no sequence context)
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(n_feat, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
            self.out = nn.Linear(hidden, N)

        def forward(self, x):
            return self.out(self.net(x))

    return {"bilstm": BiLSTM, "tcn": TCN, "mlp": MLP}[kind]()


def chunks(X, y, md, L=256):
    """Cut tracks into non-overlapping chunks of <= L rows; returns padded arrays and mask."""
    segs = []
    for s, n in zip(md.starts, md.lengths):
        for a in range(0, n, L):
            segs.append((s + a, min(L, n - a)))
    B = len(segs); F = X.shape[1]
    Xp = np.zeros((B, L, F), np.float32); yp = np.zeros((B, L), np.int64); mk = np.zeros((B, L), bool)
    for j, (a, n) in enumerate(segs):
        Xp[j, :n] = X[a:a + n]; mk[j, :n] = True
        if y is not None:
            yp[j, :n] = y[a:a + n] - 1
    return Xp, yp, mk


class Standardiser:
    def fit(self, X):
        self.mu = X.mean(0); self.sd = X.std(0) + 1e-6
        return self

    def __call__(self, X):
        return np.clip((X - self.mu) / self.sd, -5, 5).astype(np.float32)


def train(model, sets, epochs=8, lr=2e-3, batch=64, seed=0, log=print, wd=1e-4):
    """sets: list of (Xp, yp, mk) chunk arrays (already standardised)."""
    torch = _torch()
    torch.manual_seed(seed)
    Xp = np.concatenate([s[0] for s in sets]); yp = np.concatenate([s[1] for s in sets]); mk = np.concatenate([s[2] for s in sets])
    Xt = torch.from_numpy(Xp); yt = torch.from_numpy(yp); mt = torch.from_numpy(mk)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(Xp) / batch)))
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(Xp)); tot = 0.0; cnt = 0
        for j in range(0, len(Xp), batch):
            b = torch.from_numpy(perm[j:j + batch])
            logit = model(Xt[b])
            m = mt[b]
            loss = torch.nn.functional.cross_entropy(logit[m], yt[b][m])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += float(loss) * int(m.sum()); cnt += int(m.sum())
        log(f"  epoch {ep + 1}/{epochs} loss {tot / cnt:.4f}")
    return model


def predict(model, X, md, batch_cells=400_000):
    """Per-row log-probabilities over k, running whole tracks (no chunk boundaries)."""
    torch = _torch()
    model.eval()
    N = model.out.out_features if hasattr(model.out, "out_features") else model.out.out_channels
    logp = np.zeros((len(X), N), np.float32)
    order = np.argsort(md.lengths)
    with torch.no_grad():
        j = 0
        while j < len(order):
            Lmax = md.lengths[order[min(j + 1, len(order) - 1)]]
            k = j
            while k < len(order) and md.lengths[order[k]] * (k - j + 1) <= batch_cells:
                k += 1
            k = max(k, j + 1)
            idx = order[j:k]; T = md.lengths[idx].max()
            Xb = np.zeros((len(idx), T, X.shape[1]), np.float32)
            for r, t in enumerate(idx):
                s, n = md.starts[t], md.lengths[t]
                Xb[r, :n] = X[s:s + n]
            lp = torch.log_softmax(model(torch.from_numpy(Xb)), -1).numpy()
            for r, t in enumerate(idx):
                s, n = md.starts[t], md.lengths[t]
                logp[s:s + n] = lp[r, :n]
            j = k
    return logp


# ------------------------------------------------------------------------------------------ hybrid decoding
def hybrid_posterior(md, p, node, physical=True, budget=300_000):
    """Posterior marginals combining node potentials with the CT-HMM (transitions, prior, survival and, if
    physical=True, the displacement emission), integrated exactly over the per-track mobility grid."""
    from phagekin.hmm import CTTables, forward_backward
    tab = CTTables(p, md.n_bins)
    if not physical:
        tab = copy.copy(tab)
        tab.V = np.ones_like(tab.V); tab.logV = np.zeros_like(tab.logV); tab.Dg = np.zeros_like(tab.Dg); tab.sig2 = 0.5
        grid, w = np.array([1.0]), np.array([1.0])
    else:
        grid, w = np.asarray(p.s_grid), np.asarray(p.s_prior)
    N = p.N
    gam = np.zeros((len(md.df), N))
    for idx in md.batches(budget):
        lls, gs = [], []
        for s in grid:
            ts = tab.scaled(s) if physical else tab
            r = forward_backward(md, idx, ts, md.censored, want_stats=False, want_gamma=True, node=node)
            lls.append(r["ll"]); gs.append(r["gamma"])
        lls = np.array(lls) + np.log(np.maximum(w, 1e-300))[:, None]
        pw = np.exp(lls - lls.max(0)); pw /= pw.sum(0)
        g = np.einsum("sb,sbtn->btn", pw, np.array(gs))
        a = md.pad(idx)
        gam[a["rows"][a["valid"]]] = g[a["valid"]]
    return gam
