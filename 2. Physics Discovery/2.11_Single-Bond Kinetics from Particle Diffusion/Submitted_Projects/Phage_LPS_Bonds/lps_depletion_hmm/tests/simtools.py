"""Small simulator for unit tests (not the digital twin of WP4: no depletion, independent particles).

Each particle lands at k = 1 at a uniform time, its bond count follows a birth–death chain with
up-rate kon·u·(N − k) and loss-rate kloss·v·k (k = 0 ends the track), its position diffuses with
D_i(k) = s_i · D(k) (exact: the displacement between frames has variance 2 s_i ∫D(k(t)) dt per
axis), positions get white noise σ², interior frames are dropped with p_gap, and tracks with fewer
than 5 positions are removed. Units: µm, s, µm²/s, 1/s.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_movie(*, n_particles: int, n_sites: int, kon: float, kloss: float, levels: np.ndarray,
                   dt_s: float, n_frames: int, rng: np.random.Generator, tau_s: float = 0.0,
                   tau_rates: float = 0.0, sigma2_um2: float = 0.0, p_gap: float = 0.0,
                   min_positions: int = 5, drift_per_h: float = 0.0
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (tracks with a `bonds` column, per-particle truth: s, u, v).

    ``levels`` = D(1…N) in µm²/s. Mobility scale s ~ lognormal with mean 1 and sd ``tau_s``;
    rate multipliers u, v ~ gamma with mean 1 and sd ``tau_rates`` (independent). With
    ``drift_per_h`` = β every mobility is multiplied by 1 + β (t − T/2) / 3600 s, applied per frame
    interval at its midpoint.
    """
    T_end = (n_frames - 1) * dt_s
    rows, truth = [], []
    vl = np.log1p(tau_s**2)
    for pid in range(n_particles):
        s = float(np.exp(rng.normal(-vl / 2, np.sqrt(vl)))) if tau_s > 0 else 1.0
        if tau_rates > 0:
            a = 1 / tau_rates**2
            u, v = rng.gamma(a, 1 / a, size=2)
        else:
            u = v = 1.0
        t = rng.uniform(0.0, T_end)
        times, states = [t], [1]
        k = 1
        while k > 0 and t < T_end:
            up, down = kon * u * (n_sites - k), kloss * v * k
            t += rng.exponential(1.0 / (up + down))
            k += 1 if rng.random() < up / (up + down) else -1
            times.append(t)
            states.append(k)
        times = np.array(times)
        states = np.array(states)
        f0 = int(np.floor(times[0] / dt_s)) + 1
        t_stop = min(times[-1], T_end) if states[-1] == 0 else T_end
        f1 = min(int(np.floor(t_stop / dt_s)), n_frames - 1)
        if f1 < f0:
            continue
        frames = np.arange(f0, f1 + 1)
        tf = frames * dt_s
        # cumulative ∫ D(k(t)) dt at the breakpoints, then at the frame times
        seg_k = states[:-1]
        seg_D = np.where(seg_k > 0, levels[np.clip(seg_k, 1, None) - 1], 0.0)
        F_break = np.concatenate([[0.0], np.cumsum(seg_D * np.diff(times))])
        F = np.interp(tf, times, F_break)
        dF = np.diff(F, prepend=F[0])
        if drift_per_h:
            dF = dF * (1.0 + drift_per_h * (tf - 0.5 * dt_s - 0.5 * n_frames * dt_s) / 3600.0)
        steps = rng.normal(0.0, 1.0, size=(frames.size, 2)) * np.sqrt(2 * s * dF)[:, None]
        xy = rng.uniform(0, 100, size=2) + np.cumsum(steps, axis=0)
        xy += rng.normal(0.0, np.sqrt(sigma2_um2), size=xy.shape) if sigma2_um2 > 0 else 0.0
        kk = states[np.searchsorted(times, tf, side="right") - 1]
        keep = (kk > 0) & (rng.random(frames.size) >= p_gap)
        alive = np.flatnonzero(kk > 0)
        keep[alive[[0, -1]]] = True
        if keep.sum() < min_positions:
            continue
        rows.append(pd.DataFrame({"track_id": pid, "frame": frames[keep], "x_um": xy[keep, 0],
                                  "y_um": xy[keep, 1], "bonds": kk[keep]}))
        truth.append({"track_id": pid, "s": s, "u": u, "v": v})
    tracks = pd.concat(rows, ignore_index=True)
    tracks["t_s"] = tracks["frame"] * dt_s
    return tracks, pd.DataFrame(truth)
