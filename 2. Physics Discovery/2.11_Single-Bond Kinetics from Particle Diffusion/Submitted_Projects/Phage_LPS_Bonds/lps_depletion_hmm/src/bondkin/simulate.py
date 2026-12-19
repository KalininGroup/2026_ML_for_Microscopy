"""The digital twin: a simulator of model M1 with known truth (07 § 11; WP4).

Generative model, per movie:

- the field starts empty (no track at frame 0); particles land as a Poisson process with rate
  Λ·c(t) (1/s), each with k = 1;
- every bound particle gains a bond at rate kon·u·(N − k)·c(t), loses one by release at rate
  koff·w_off·k and by cleavage at rate kdig·w_dig·k; at k = 0 it leaves;
- every cleavage destroys one LPS: c(t) = 1 − (cleavages so far)/L0 (L0 = ∞: no depletion);
- mobility D(k) = D_anchor/(k + δ) times the particle's scale s, optionally times a linear drift
  1 + β (t − T/2)/3600 s; displacement over a frame interval is Gaussian with per-axis variance
  2 s ∫D dt (exact integral over the piecewise-constant path);
- observation at every frame while bound: true position + N(0, σ²) per axis; each frame is
  missed independently with probability p_gap; only labelled particles (probability
  label_fraction) are observed; tracks with fewer than ``min_positions`` positions are dropped.

Particle multipliers: s lognormal with mean 1 and sd τ_D; u gamma with mean 1 and sd τ_on;
loss multipliers gamma with mean 1: one shared by release and cleavage (``loss_mode="shared"``,
sd τ_loss) or independent (``"independent"``, sd τ_off and τ_dig). Which one is true is open
(07 § 1 item 2).

Numerics (the plan's fallback, documented): time advances on a grid h = min(dt, 1 s) (dt/h
integer); within a grid step every particle follows an exact Gillespie path at the c of the
step's start; c is updated with the step's cleavages at its end. The error is of order
h·(dc/dt), i.e. < 10⁻⁵ in c at the depletion rates of the data.

Units: µm, s, µm²/s, 1/s. All randomness from one seed (NumPy's generator seeds Numba's).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from numba import njit

from .ladder import ladder


@dataclass
class TwinParams:
    """Inputs of one twin movie (units in the names; rates 1/s)."""

    n_sites: int
    dt_s: float
    n_frames: int
    kon_per_s: float
    koff_per_s: float
    kdig_per_s: float
    D_anchor_um2_s: float
    delta: float
    landing_rate_per_s: float          # Λ, all particles (labelled or not), at c = 1
    L0: float = np.inf                 # LPS inventory of the field (molecules); inf: no depletion
    tau_D: float = 0.133
    tau_on: float = 0.0
    tau_loss: float = 0.0
    tau_off: float = 0.0
    tau_dig: float = 0.0
    loss_mode: str = "shared"
    sigma2_um2: float = 0.0
    p_gap: float = 0.0
    label_fraction: float = 1.0
    min_positions: int = 5
    drift_per_h: float = 0.0
    field_um: float = 100.0

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class TwinMovie:
    params: TwinParams
    seed: int
    movie_id: str
    tracks: pd.DataFrame               # dataset format + bonds
    particles: pd.DataFrame            # every particle that landed: truth per particle
    c_frames: np.ndarray               # c at every frame time
    n_cleavages: int
    extras: dict = field(default_factory=dict)


@njit(cache=True)
def _gamma_mult(tau):
    if tau <= 0.0:
        return 1.0
    a = 1.0 / (tau * tau)
    return np.random.gamma(a, 1.0 / a)


@njit(cache=True)
def _run(seed, N, kon, koff, kdig, levels, dt, n_frames, m_sub, lam, L0inv, tau_D, tau_on,
         tau_lo, tau_di, shared_loss, sigma, p_gap, label_fraction, drift, field_um, p_cap,
         o_cap):
    np.random.seed(seed)
    h = dt / m_sub
    T = (n_frames - 1) * dt
    n_grid = (n_frames - 1) * m_sub
    vl = np.log1p(tau_D * tau_D)
    # particle state and truth
    k = np.zeros(p_cap, np.int64)
    s = np.ones(p_cap)
    u = np.ones(p_cap)
    wo = np.ones(p_cap)
    wd = np.ones(p_cap)
    lab = np.zeros(p_cap, np.bool_)
    t_land = np.zeros(p_cap)
    t_end = np.full(p_cap, np.inf)
    xs = np.zeros(p_cap)
    ys = np.zeros(p_cap)
    acc = np.zeros(p_cap)
    alive = np.empty(p_cap, np.int64)
    n_alive = 0
    n_p = 0
    # observations
    o_pid = np.empty(o_cap, np.int64)
    o_frame = np.empty(o_cap, np.int64)
    o_x = np.empty(o_cap)
    o_y = np.empty(o_cap)
    o_k = np.empty(o_cap, np.int64)
    n_o = 0
    c = 1.0
    c_frames = np.ones(n_frames)
    n_dig_total = 0
    for g in range(n_grid):
        t0 = g * h
        t1 = t0 + h
        dfac = 1.0 + drift * (t0 + 0.5 * h - 0.5 * T) / 3600.0
        # landings
        n_new = np.random.poisson(lam * c * h)
        for _ in range(n_new):
            if n_p >= p_cap:
                return -1, n_p, n_o, n_dig_total, k, s, u, wo, wd, lab, t_land, t_end, \
                    o_pid, o_frame, o_x, o_y, o_k, c_frames
            i = n_p
            n_p += 1
            k[i] = 1
            s[i] = np.exp(np.random.normal(-0.5 * vl, np.sqrt(vl))) if tau_D > 0 else 1.0
            u[i] = _gamma_mult(tau_on)
            if shared_loss:
                wo[i] = _gamma_mult(tau_lo)
                wd[i] = wo[i]
            else:
                wo[i] = _gamma_mult(tau_lo)
                wd[i] = _gamma_mult(tau_di)
            lab[i] = np.random.random() < label_fraction
            t_land[i] = t0 + np.random.random() * h
            xs[i] = np.random.random() * field_um
            ys[i] = np.random.random() * field_um
            acc[i] = 0.0
            alive[n_alive] = i
            n_alive += 1
        # bond dynamics within the step, c frozen
        n_dig = 0
        j = 0
        while j < n_alive:
            i = alive[j]
            tt = max(t0, t_land[i])
            kk = k[i]
            gone = False
            while True:
                up = kon * u[i] * (N - kk) * c
                off = koff * wo[i] * kk
                dg = kdig * wd[i] * kk
                tot = up + off + dg
                tau = np.random.exponential(1.0 / tot) if tot > 0 else np.inf
                if tt + tau >= t1:
                    acc[i] += levels[kk - 1] * dfac * (t1 - tt)
                    break
                acc[i] += levels[kk - 1] * dfac * tau
                tt += tau
                r = np.random.random() * tot
                if r < up:
                    kk += 1
                else:
                    kk -= 1
                    if r >= up + off:
                        n_dig += 1
                if kk == 0:
                    gone = True
                    t_end[i] = tt
                    break
            k[i] = kk
            if gone:
                alive[j] = alive[n_alive - 1]
                n_alive -= 1
            else:
                j += 1
        n_dig_total += n_dig
        c = max(c - n_dig * L0inv, 0.0)
        # frame boundary: move and observe the bound particles
        if (g + 1) % m_sub == 0:
            f = (g + 1) // m_sub
            c_frames[f] = c
            for jj in range(n_alive):
                i = alive[jj]
                sd = np.sqrt(2.0 * s[i] * acc[i])
                xs[i] += np.random.normal() * sd
                ys[i] += np.random.normal() * sd
                acc[i] = 0.0
                if lab[i] and np.random.random() >= p_gap:
                    if n_o >= o_cap:
                        return -2, n_p, n_o, n_dig_total, k, s, u, wo, wd, lab, t_land, \
                            t_end, o_pid, o_frame, o_x, o_y, o_k, c_frames
                    o_pid[n_o] = i
                    o_frame[n_o] = f
                    o_x[n_o] = xs[i] + np.random.normal() * sigma
                    o_y[n_o] = ys[i] + np.random.normal() * sigma
                    o_k[n_o] = k[i]
                    n_o += 1
    return 0, n_p, n_o, n_dig_total, k, s, u, wo, wd, lab, t_land, t_end, o_pid, o_frame, o_x, \
        o_y, o_k, c_frames


def substeps(dt_s: float) -> int:
    """Grid steps per frame: h = min(dt, 1 s) with dt/h an integer."""
    return max(1, int(round(dt_s / min(dt_s, 1.0))))


def simulate_movie(p: TwinParams, seed: int, movie_id: str = "TWIN") -> TwinMovie:
    """Simulate one movie; tracks in the dataset's format (columns movie_id, track_id, frame,
    t_s, x_um, y_um, bonds), sorted by (track_id, frame)."""
    if p.loss_mode not in ("shared", "independent"):
        raise ValueError(p.loss_mode)
    lev = ladder(p.D_anchor_um2_s, p.n_sites, p.delta)
    T = (p.n_frames - 1) * p.dt_s
    exp_land = p.landing_rate_per_s * T
    p_cap = int(exp_land + 10 * np.sqrt(exp_land) + 100)
    o_cap = int(max(1e5, exp_land * p.label_fraction * 600 / p.dt_s))
    seed32 = int(np.random.default_rng(seed).integers(0, 2**31 - 1))
    for _ in range(8):
        out = _run(seed32, p.n_sites, p.kon_per_s, p.koff_per_s, p.kdig_per_s, lev, p.dt_s,
                   p.n_frames, substeps(p.dt_s), p.landing_rate_per_s,
                   0.0 if not np.isfinite(p.L0) else 1.0 / p.L0, p.tau_D, p.tau_on,
                   p.tau_loss if p.loss_mode == "shared" else p.tau_off, p.tau_dig,
                   p.loss_mode == "shared", np.sqrt(p.sigma2_um2), p.p_gap, p.label_fraction,
                   p.drift_per_h, p.field_um, p_cap, o_cap)
        status = out[0]
        if status == -1:
            p_cap *= 2
        elif status == -2:
            o_cap *= 2
        else:
            break
    else:
        raise RuntimeError("capacity never sufficient")
    (_, n_p, n_o, n_dig, k, s, u, wo, wd, lab, t_land, t_end, o_pid, o_frame, o_x, o_y, o_k,
     c_frames) = out
    obs = pd.DataFrame({"pid": o_pid[:n_o], "frame": o_frame[:n_o], "x_um": o_x[:n_o],
                        "y_um": o_y[:n_o], "bonds": o_k[:n_o]})
    n_pos = obs.groupby("pid").size()
    keep = n_pos.index[n_pos >= p.min_positions]
    obs = obs[obs.pid.isin(keep)]
    first = obs.groupby("pid").frame.min().sort_values(kind="stable")
    tid = pd.Series(np.arange(first.size), index=first.index)
    obs = obs.assign(track_id=tid.loc[obs.pid].to_numpy())
    obs = obs.sort_values(["track_id", "frame"], kind="stable").reset_index(drop=True)
    tracks = pd.DataFrame({"movie_id": movie_id, "track_id": obs.track_id.astype(np.int64),
                           "frame": obs.frame.astype(np.int64),
                           "t_s": obs.frame.to_numpy() * p.dt_s,
                           "x_um": obs.x_um.astype(np.float32),
                           "y_um": obs.y_um.astype(np.float32),
                           "bonds": obs.bonds.astype(np.int64)})
    parts = pd.DataFrame({"pid": np.arange(n_p), "t_land_s": t_land[:n_p],
                          "t_end_s": np.where(np.isfinite(t_end[:n_p]), t_end[:n_p], np.nan),
                          "labelled": lab[:n_p], "s": s[:n_p], "u": u[:n_p], "w_off": wo[:n_p],
                          "w_dig": wd[:n_p]})
    parts["track_id"] = tid.reindex(parts.pid).to_numpy()
    return TwinMovie(params=p, seed=seed, movie_id=movie_id, tracks=tracks, particles=parts,
                     c_frames=np.asarray(c_frames), n_cleavages=int(n_dig))


def summary_stats(tracks: pd.DataFrame, dt_s: float, n_frames: int, n_sites: int | None = None
                  ) -> dict:
    """Statistics compared between a real movie and its twins (07 § 11, twin acceptance).

    Works on any tracks table sorted by (track_id, frame); the bond statistics need a ``bonds``
    column (bond examples and twins). Units: s, µm²/s.
    """
    t = tracks.sort_values(["track_id", "frame"], kind="stable")
    g = t.groupby("track_id", sort=False)
    first, last, npos = g.frame.min(), g.frame.max(), g.size()
    span = (last - first + 1)
    dur = (last - first) * dt_s
    out = {
        "n_tracks": int(npos.size), "n_positions": int(len(t)),
        "share_censored": float(np.mean(last == n_frames - 1)),
        "p_gap": float(1 - len(t) / span.sum()),
        "duration_q10_s": float(dur.quantile(0.1)), "duration_q50_s": float(dur.quantile(0.5)),
        "duration_q90_s": float(dur.quantile(0.9)),
    }
    land = np.bincount((first.to_numpy() * dt_s // 600).astype(int), minlength=6)[:6]
    for i, n in enumerate(land):
        out[f"landings_{i * 10:02d}_{i * 10 + 10:02d}min"] = int(n)
    same_track = t.track_id.diff().to_numpy() == 0
    df = t.frame.diff().to_numpy()
    r2 = (t.x_um.diff() ** 2 + t.y_um.diff() ** 2).to_numpy()
    one = same_track & (df == 1)
    out["D_onestep_um2_s"] = float(np.nanmean(r2[one]) / (4 * dt_s))
    if "bonds" in t.columns and n_sites:
        k = t.bonds.to_numpy()
        occ = np.bincount(k, minlength=n_sites + 1)[1:] / k.size
        for j in range(n_sites):
            out[f"occ_k{j + 1}"] = float(occ[j])
        dk = np.diff(k, prepend=k[0])
        changing = same_track & (dk != 0)
        out["share_steps_changing"] = float(changing.sum() / same_track.sum())
        out["share_changes_ge2"] = float((same_track & (np.abs(dk) >= 2)).sum()
                                         / max(changing.sum(), 1))
        const = one & (dk == 0)
        kprev = np.roll(k, 1)
        for j in range(1, min(n_sites, 6) + 1):
            sel = const & (kprev == j)
            out[f"D_k{j}_um2_s"] = float(r2[sel].mean() / (4 * dt_s)) if sel.sum() > 50 \
                else float("nan")
        out["share_start_k1"] = float(np.mean(g.bonds.first() == 1))
    return out
