"""Forward simulator of a movie under the official kinetic model (Stage 2 null tests, Stage 8 recovery).

Per particle i (rates drawn once, uniform +-het around the movie values):
    k -> k+1   rate kon_i (N - k) c(t)
    k -> k-1   rate (koff_i + kdig_i) k         (a fraction kdig_i/(koff_i+kdig_i) of losses digest LPS)
    k = 0      particle leaves (track ends)
Population coupling: every digestion removes one LPS unit, c <- c - 1/lps0 (lps0 = LPS units in the
field at c = 1; lps0 = inf disables depletion). Arrivals: Poisson, rate arrival0 * c(t), all particles
(labelled with probability label_fraction) land with k = 1 at a uniform position in the field.
Mobility: D_k = D_i * (k + delta)^(-alpha) (delta = 0, alpha = 1: independent-anchor 1/k law).
Positions are integrated on a sub-frame grid h <= max_h; observations at frame times carry
Gaussian localisation noise sigma_loc and go missing independently with probability p_missing.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd


@dataclass
class SimParams:
    N: int = 6
    kon: float = 0.015
    koff: float = 0.005
    kdig: float = 0.0
    D_anchor: float = 0.5
    delta: float = 0.0
    alpha: float = 1.0
    sigma_loc: float = 0.03
    dt: float = 1.0
    movie_s: float = 3600.0
    field_um: float = 100.0
    arrival0: float = 0.3          # particles / s on the whole field at c = 1 (all, labelled or not)
    label_fraction: float = 1.0
    p_missing: float = 0.0
    het: float = 0.2               # half-width of the uniform per-particle multiplier
    het_D: float = 0.0             # same for D (0 = identical mobility)
    lps0: float = np.inf
    max_h: float = 0.1
    beta: float = 1.0              # gain law exponent: rate kon (N-k)^beta c
    gamma: float = 1.0             # loss law exponent: rate (koff+kdig) k^gamma
    seed: int = 0

    def as_dict(self):
        return asdict(self)


def simulate_movie(p: SimParams):
    """Return (tracks DataFrame with true `bonds`, per-frame population DataFrame)."""
    rng = np.random.default_rng(p.seed)
    n_sub = max(1, int(np.ceil(p.dt / p.max_h - 1e-9)))
    h = p.dt / n_sub
    n_frames = int(round(p.movie_s / p.dt))

    # alive-particle state arrays
    k = np.zeros(0, int); x = np.zeros(0); y = np.zeros(0)
    kon_i = np.zeros(0); koff_i = np.zeros(0); kdig_i = np.zeros(0); D_i = np.zeros(0)
    lab = np.zeros(0, bool); pid = np.zeros(0, int)
    next_pid = 0
    c = 1.0
    rec = []          # per-frame arrays of labelled observations
    pop = []

    def mult(n, w):
        return 1 + w * (2 * rng.random(n) - 1) if w > 0 else np.ones(n)

    for f in range(n_frames):
        if f > 0:
            for _ in range(n_sub):
                # arrivals during this sub-step (land at a uniform time inside it; ignore the sub-step offset)
                na = rng.poisson(p.arrival0 * c * h)
                if na:
                    k = np.r_[k, np.ones(na, int)]
                    x = np.r_[x, rng.random(na) * p.field_um]; y = np.r_[y, rng.random(na) * p.field_um]
                    kon_i = np.r_[kon_i, p.kon * mult(na, p.het)]
                    koff_i = np.r_[koff_i, p.koff * mult(na, p.het)]
                    kdig_i = np.r_[kdig_i, p.kdig * mult(na, p.het)]
                    D_i = np.r_[D_i, p.D_anchor * mult(na, p.het_D)]
                    lab = np.r_[lab, rng.random(na) < p.label_fraction]
                    pid = np.r_[pid, np.arange(next_pid, next_pid + na)]
                    next_pid += na
                if k.size == 0:
                    continue
                # diffusion with the state at the start of the sub-step
                s = np.sqrt(2 * D_i * (k + p.delta) ** (-p.alpha) * h)
                x += s * rng.standard_normal(k.size); y += s * rng.standard_normal(k.size)
                # competing transitions
                r_up = kon_i * (p.N - k) ** p.beta * c
                r_dn = (koff_i + kdig_i) * k ** p.gamma
                r = r_up + r_dn
                ev = rng.random(k.size) < -np.expm1(-r * h)
                if ev.any():
                    up = ev & (rng.random(k.size) * r < r_up)
                    dn = ev & ~up
                    dig = dn & (rng.random(k.size) * (koff_i + kdig_i) < kdig_i)
                    k = k + up - dn
                    if np.isfinite(p.lps0):
                        c = max(c - dig.sum() / p.lps0, 0.0)
                    gone = k == 0
                    if gone.any():
                        keep = ~gone
                        k, x, y = k[keep], x[keep], y[keep]
                        kon_i, koff_i, kdig_i, D_i = kon_i[keep], koff_i[keep], kdig_i[keep], D_i[keep]
                        lab, pid = lab[keep], pid[keep]
        # observe labelled particles at frame f
        obs = lab & (rng.random(k.size) >= p.p_missing)
        if obs.any():
            n = obs.sum()
            rec.append((pid[obs], np.full(n, f), x[obs] + p.sigma_loc * rng.standard_normal(n),
                        y[obs] + p.sigma_loc * rng.standard_normal(n), k[obs]))
        pop.append((f, f * p.dt, c, int(k.sum()), int(k.size), int(k[lab].sum()), int(lab.sum())))

    if rec:
        cols = [np.concatenate(z) for z in zip(*rec)]
        df = pd.DataFrame({"pid": cols[0], "frame": cols[1], "x_um": cols[2], "y_um": cols[3], "bonds": cols[4]})
    else:
        df = pd.DataFrame(columns=["pid", "frame", "x_um", "y_um", "bonds"])
    first = df.groupby("pid")["frame"].transform("min")
    order = df.assign(first=first).sort_values(["first", "pid"])["pid"].unique()
    df["track_id"] = pd.Series(np.arange(1, len(order) + 1), index=order).reindex(df["pid"]).to_numpy()
    df["t_s"] = df["frame"] * p.dt
    df["movie_id"] = f"SIM{p.seed}"
    df = df.sort_values(["track_id", "frame"]).reset_index(drop=True)
    popdf = pd.DataFrame(pop, columns=["frame", "t_s", "c", "B_total", "n_bound", "B_labelled", "n_labelled"])
    return df[["movie_id", "track_id", "frame", "t_s", "x_um", "y_um", "bonds"]], popdf
