"""Synthetic phage tracks with known bond numbers (continuous-time kinetics, exact Brownian
motion inside each frame, per-particle rate scatter, missed frames, tracking loss, censoring)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate(rng, N=6, D1=0.45, alpha=0.75, kon=0.012, gamma=0.010, c_end=1.0, sigma=0.0,
             dt=1.0, n_frames=3600, land_rate=0.15, scatter=0.2, p_miss=0.04, k_lost=2e-4,
             p_n2=0.03, d_scatter=0.0):
    T = n_frames * dt
    n_part = rng.poisson(land_rate * T)
    rows = []
    for tid in range(1, n_part + 1):
        t0 = rng.uniform(0, T)
        fk, fg = rng.uniform(1 - scatter, 1 + scatter, 2)
        fD = np.exp(rng.normal(0, d_scatter))  # per-particle mobility scale
        n = 2 if rng.random() < p_n2 else 1
        # event list: (time, new n)
        t, seg = t0, [(t0, n)]
        while n > 0 and t < T:
            c = 1 - (1 - c_end) * t / T
            up, dn = kon * fk * c * (N - n), gamma * fg * n
            tot = up + dn + k_lost
            t += rng.exponential(1 / tot)
            u = rng.random() * tot
            if u < up:
                n += 1
            elif u < up + dn:
                n -= 1
            else:
                n = -1  # tracking lost
            seg.append((t, n))
        # sample at frame times
        f0 = int(np.ceil(t0 / dt))
        ts = np.array([s[0] for s in seg])
        ns = np.array([s[1] for s in seg])
        frames, bonds, x, y = [], [], [], []
        X = rng.uniform(0, 100, 2)
        prev_t = t0
        for f in range(f0, n_frames):
            tf = f * dt
            k = np.searchsorted(ts, tf, side="right") - 1
            if ns[k] <= 0:
                break
            # integrate variance over [prev_t, tf]
            var = 0.0
            a = prev_t
            ks = np.searchsorted(ts, prev_t, side="right") - 1
            for kk in range(ks, k + 1):
                b = min(tf, ts[kk + 1]) if kk + 1 < len(ts) else tf
                nk = max(ns[kk], 1)
                var += 2 * fD * D1 / (1 + alpha * (nk - 1)) * (b - a)
                a = b
            X = X + rng.normal(0, np.sqrt(var), 2)
            prev_t = tf
            frames.append(f)
            bonds.append(ns[k])
            x.append(X[0])
            y.append(X[1])
        if len(frames) < 2:
            continue
        frames = np.array(frames)
        keep = rng.random(len(frames)) > p_miss
        keep[0] = keep[-1] = True
        fr = frames[keep]
        rows.append(pd.DataFrame(dict(track_id=tid, frame=fr, t_s=fr * dt,
                                      x_um=np.array(x)[keep] + rng.normal(0, sigma, keep.sum()),
                                      y_um=np.array(y)[keep] + rng.normal(0, sigma, keep.sum()),
                                      bonds=np.array(bonds)[keep].astype(np.int8))))
    df = pd.concat(rows, ignore_index=True)
    df["movie_id"] = "SIM"
    return df
