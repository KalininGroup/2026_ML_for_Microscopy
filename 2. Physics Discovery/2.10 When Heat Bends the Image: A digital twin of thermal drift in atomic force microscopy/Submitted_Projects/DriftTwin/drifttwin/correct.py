"""Causal drift forecasts for prospective scan correction: the twin's Kalman filter and baselines.

Every method returns c (3, N): the offset applied to the scanner (x, y) and subtracted from the height
channel (z) for the scan line that starts at t[k], using only information available at t[k].
"""
from __future__ import annotations

import numpy as np

from .twin import NODES, SENSOR_NODE, Twin

IX = {k: i for i, k in enumerate(NODES)}


def _last_fix_index(obs, N):
    """For each k, the position in obs.fix_idx of the latest fix with fix_idx <= k (-1 if none)."""
    j = np.searchsorted(obs.fix_idx, np.arange(N), side="right") - 1
    return j


def zline_track(obs, n=5):
    """z from the height channel: mean of the last n completed line means (what any AFM sees)."""
    N = len(obs.t); cz = np.zeros(N)
    if obs.zline is None:
        return None
    cs = np.concatenate([[0.0], np.cumsum(obs.zline)])
    for k in range(1, N):
        a = max(0, k - n)
        cz[k] = (cs[k] - cs[a]) / (k - a)
    return cz


def with_ztrack(c, obs):
    """Baselines get the same z information as the twin: z follows the height-channel line means."""
    cz = zline_track(obs)
    if cz is not None:
        c = c.copy(); c[2] = cz
    return c


def none(obs):
    return np.zeros((3, len(obs.t)))


def offset_tracking(obs):
    """Re-centre on the last position fix (Checa Nualart et al. 2023 style tracking)."""
    N = len(obs.t); j = _last_fix_index(obs, N)
    c = np.zeros((3, N)); m = j >= 0
    c[:, m] = obs.fix[:, j[m]]
    return c


def linear_extrapolation(obs):
    """Constant-velocity extrapolation from the last two fixes (unDrift / Mosse et al. 2026 style)."""
    N = len(obs.t); j = _last_fix_index(obs, N)
    c = offset_tracking(obs)
    tf = obs.t[obs.fix_idx]
    for k in np.where(j >= 1)[0]:
        a, b = j[k] - 1, j[k]
        v = (obs.fix[:, b] - obs.fix[:, a]) / (tf[b] - tf[a])
        c[:, k] = obs.fix[:, b] + v * (obs.t[k] + 0.25 - tf[b])
    return c


def _sensor_matrix(obs, lags_min=(), use_f0=False):
    cols = [obs.H - obs.H[0]] + [y - y[0] for y in obs.sensors.values()]
    if use_f0 and obs.f0 is not None:
        k = np.searchsorted(obs.f0_t, obs.t, side="right") - 1
        cols.append(obs.f0[k.clip(0)] - obs.f0[0])
    base = np.array(cols)
    feats = [base]
    for tau in lags_min:
        a = 1.0 / (tau * 60.0 + 1.0)
        f = np.zeros_like(base); acc = np.zeros(base.shape[0])
        for k in range(base.shape[1]):
            acc += a * (base[:, k] - acc); f[:, k] = acc
        feats.append(f)
    return np.vstack(feats + [np.ones((1, base.shape[1]))])


class SensorRegression:
    """Thermal-error compensation from temperature sensors, as in machine tools (Mares et al. 2020):
    a linear map from sensor rises (optionally plus low-pass filtered copies, i.e. a transfer-function
    model) to drift, fitted on the calibration run. Online, its offset is re-zeroed at every fix."""

    def __init__(self, lags_min=(), ridge=1e-2, use_f0=False):
        self.lags = lags_min; self.ridge = ridge; self.use_f0 = use_f0

    def fit(self, obs):
        F = _sensor_matrix(obs, self.lags, self.use_f0)[:, obs.fix_idx].T
        sc = np.sqrt((F ** 2).sum(0)) + 1e-9
        Fs = F / sc
        self.W = np.linalg.solve(Fs.T @ Fs + self.ridge * np.eye(F.shape[1]), Fs.T @ obs.fix.T).T / sc
        return self

    def forecast(self, obs, rezero=True):
        p = self.W @ _sensor_matrix(obs, self.lags, self.use_f0)
        if not rezero:
            return p
        N = len(obs.t); j = _last_fix_index(obs, N); c = p.copy(); m = j >= 0
        c[:, m] = p[:, m] + (obs.fix[:, j[m]] - p[:, obs.fix_idx[j[m]]])
        return c


def heater_forecast(obs, tw: Twin, k0, L):
    """Predicted heater rise for steps k0..k0+L-1 from the programme setpoint: the heater tracks the
    setpoint while heating/holding but cannot cool faster than its passive cooling law, identified on
    the calibration run (dH/dt = a + b*H)."""
    sp = obs.setpoint[k0:k0 + L]
    H = float(obs.H[k0]); out = np.empty(len(sp))
    a, b = tw.cool_law
    for j, s_ in enumerate(sp):
        if s_ >= H - 0.2:
            H = s_
        else:
            H = max(s_, H + (a + b * H) * tw.dt)
        out[j] = H
    return out - obs.H[0]


def kalman(obs, tw: Twin, use_fix=True, use_zline=True, use_f0=True, use_sensors=True,
           q_T=2e-3, q_v=(2e-3, 2e-3, 5e-3), sensor_sigma=0.05, f0_sigma=0.5, return_states=False,
           plan_every=None, plan_len=None, plan_offset=0, forecast_at=None):
    """If plan_every is set, also returns a frame-ahead plan: at each frame start the whole next frame
    is forecast from the filtered state, driven by the programme (no further measurements), with
    its 1-sigma uncertainty (Mosse et al. 2026-style prospective correction, uncertainty-aware)."""
    """Twin as a Kalman filter. State: 7 node rises + (position, velocity) of a residual drift per axis.
    The residual is an integrated random walk, i.e. a Matern-3/2-like GP on top of the physics."""
    N = len(obs.t); dt = tw.dt
    Ad, bd = tw.discrete(); Cd, hd = tw.output_rows()
    n = 13
    F = np.eye(n); F[:7, :7] = Ad
    for a in range(3):
        F[7 + a, 10 + a] = dt
    B = np.zeros(n); B[:7] = bd
    Q = np.zeros((n, n)); Q[:7, :7] = np.eye(7) * q_T ** 2 * dt
    for a in range(3):
        q = q_v[a] ** 2
        Q[np.ix_([7 + a, 10 + a], [7 + a, 10 + a])] = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
    Hd = np.zeros((3, n)); Hd[:, :7] = Cd; Hd[:, 7:10] = np.eye(3)
    x = np.zeros(n); P = np.zeros((n, n)); P[7:10, 7:10] = np.eye(3) * 1.0; P[10:, 10:] = np.eye(3) * 1e-4
    dH = obs.H - obs.H[0]
    sens = [(np.zeros(n), y - y[0]) for y in obs.sensors.values()] if use_sensors else []
    for (row, _), name in zip(sens, obs.sensors.keys()):
        row[IX[SENSOR_NODE[name]]] = tw.sensor_gain.get(name, 1.0)
    f0_map = {}
    if use_f0 and obs.f0 is not None:
        kk = np.searchsorted(obs.t, obs.f0_t).clip(0, N - 1)
        f0_map = {int(k): v - obs.f0[0] for k, v in zip(kk, obs.f0)}
    f0_row = np.zeros(n); f0_row[IX["K"]] = tw.f0_gain
    fix_map = {int(k): obs.fix[:, i] for i, k in enumerate(obs.fix_idx)} if use_fix else {}
    c = np.zeros((3, N)); states = np.zeros((n, N)) if return_states else None
    forecasts = {}
    plan = np.zeros((3, N)) if plan_every else None
    plan_sd = np.zeros((3, N)) if plan_every else None

    def upd(x, P, h, y, r):
        S = h @ P @ h + r
        K = P @ h / S
        x = x + K * (y - h @ x)
        P = P - np.outer(K, h @ P)
        return x, P

    for k in range(N):
        if k > 0:
            x = F @ x + B * dH[k - 1]
            P = F @ P @ F.T + Q
        for row, y in sens:
            x, P = upd(x, P, row, y[k], sensor_sigma ** 2)
        if k in f0_map:
            x, P = upd(x, P, f0_row, f0_map[k], f0_sigma ** 2)
        if use_zline and obs.zline is not None and k > 0:
            h = Hd[2].copy(); y = obs.zline[k - 1] - hd[2] * dH[k - 1]
            x, P = upd(x, P, h, y, obs.zline_sigma ** 2)
        if k in fix_map:
            for a in range(3):
                h = Hd[a]; y = fix_map[k][a] - hd[a] * dH[k]
                x, P = upd(x, P, h, y, obs.fix_sigma[a] ** 2)
        P = 0.5 * (P + P.T)
        x1 = F @ x + B * dH[k]
        out0 = Hd @ x + hd * dH[k]; out1 = Hd @ x1 + hd * dH[k]
        c[:, k] = out0 + 0.25 * (out1 - out0)
        if return_states:
            states[:, k] = x
        is_plan = plan_every and k >= plan_offset and (k - plan_offset) % plan_every == 0
        if is_plan or (forecast_at is not None and k in forecast_at):
            L = min(plan_len or plan_every or forecast_at[k], N - k)
            if forecast_at is not None and k in forecast_at:
                L = max(L, min(forecast_at[k], N - k))
            hp = heater_forecast(obs, tw, k, L)
            xf, Pf = x.copy(), P.copy()
            Phi = np.eye(n); Pn = np.zeros((n, n)); I_n = np.eye(n)
            traj = np.zeros((3, L)); sd = np.zeros((3, L)); dsd = np.zeros((3, L))
            for j in range(L):
                traj[:, j] = Hd @ xf + hd * hp[j]
                sd[:, j] = np.sqrt(np.einsum("ij,jk,ik->i", Hd, Pf, Hd))
                # sd of the change since the forecast start (what distorts a frame):
                # Var(x_j - x_0) = (Phi - I) P0 (Phi - I)^T + accumulated process noise
                M = Hd @ (Phi - I_n)
                dsd[:, j] = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", M, P, M)
                                            + np.einsum("ij,jk,ik->i", Hd, Pn, Hd), 0, None))
                xf = F @ xf + B * hp[j]
                Pf = F @ Pf @ F.T + Q
                Phi = F @ Phi; Pn = F @ Pn @ F.T + Q
            if is_plan:
                Lp = min(plan_len or plan_every, L)
                plan[:, k:k + Lp] = traj[:, :Lp]; plan_sd[:, k:k + Lp] = sd[:, :Lp]
            if forecast_at is not None and k in forecast_at:
                forecasts[k] = (traj, sd, dsd)
    if plan_every or forecast_at is not None:
        return {"c": c, "plan": plan, "plan_sd": plan_sd, "states": states, "forecasts": forecasts}
    return (c, states) if return_states else c


# ---------------- heater-history regression (added after external audit) ----------------
HH_TAUS_S = (5, 20, 60, 120, 300, 600, 1200, 2400, 4800)


def _hh_features(H, taus=HH_TAUS_S, state=None):
    """Heater rise plus exponentially filtered copies (one per time constant). Returns (F, last_state)."""
    H = np.asarray(H, float)
    acc = np.zeros(len(taus)) if state is None else state.copy()
    a = np.array([1.0 / (t + 1.0) for t in taus])
    F = np.empty((len(taus) + 2, len(H)))
    for k, h in enumerate(H):
        acc += a * (h - acc)
        F[0, k] = h; F[1:-1, k] = acc; F[-1, k] = 1.0
    return F, acc


class HeaterHistory:
    """Linear map from the heater temperature history (heater rise + 9 low-pass copies, 5 s to 80 min) to
    drift, fitted by ridge regression on the calibration fixes, re-anchored to the latest position fix.
    A thermal-error-compensation model in the machine-tool tradition (Mares et al. 2020); proposed as a
    comparator by an external audit of v1. It uses no holder sensors and no height channel for XY."""

    def __init__(self, ridge=1.0, taus=HH_TAUS_S):
        self.ridge = ridge; self.taus = taus

    def fit(self, obs):
        F, _ = _hh_features(obs.H - obs.H[0], self.taus)
        X = F[:, obs.fix_idx].T          # features in K (unscaled), ridge penalty in K^2 units
        self.W = np.linalg.solve(X.T @ X + self.ridge * np.eye(X.shape[1]), X.T @ obs.fix.T).T
        return self

    def raw(self, obs):
        F, _ = _hh_features(obs.H - obs.H[0], self.taus)
        return self.W @ F

    def forecast(self, obs, fixes=True):
        p = self.raw(obs)
        if not fixes:
            return p
        N = len(obs.t); j = _last_fix_index(obs, N); c = p.copy(); m = j >= 0
        c[:, m] = p[:, m] + (obs.fix[:, j[m]] - p[:, obs.fix_idx[j[m]]])
        return c

    def plan(self, obs, tw, frame=256):
        """Frame-ahead plan: at each frame start, advance the filter states with the programmed heater
        (same heater forecast the twin uses) and re-anchor to the latest fix available then."""
        N = len(obs.t); dH = obs.H - obs.H[0]
        F, _ = _hh_features(dH, self.taus)
        p_meas = self.W @ F
        j = _last_fix_index(obs, N)
        out = np.zeros((3, N)); a = np.array([1.0 / (t + 1.0) for t in self.taus])
        for k0 in range(0, N, frame):
            L = min(frame, N - k0)
            hp = heater_forecast(obs, tw, k0, L)
            acc = F[1:-1, k0].copy(); Fp = np.empty((F.shape[0], L))
            for i, h in enumerate(hp):
                if i:
                    acc += a * (h - acc)
                Fp[0, i] = h; Fp[1:-1, i] = acc; Fp[-1, i] = 1.0
            pp = self.W @ Fp
            off = (obs.fix[:, j[k0]] - p_meas[:, obs.fix_idx[j[k0]]]) if j[k0] >= 0 else 0.0
            out[:, k0:k0 + L] = pp + (off[:, None] if j[k0] >= 0 else 0.0)
        return out


# ---------------- v3: noise-weighted re-anchoring, height-residual Z, sample-temperature map ----------------
def rw_offsets(p, fix_idx, fix, t, q, sigma, axes=(0, 1)):
    """Offset applied on top of a forecast p (3, N): a scalar random-walk Kalman filter per axis on the
    residual (fix - forecast) (Kalman 1960). Between fixes the offset variance grows as q*dt; a fix with
    noise sigma updates it with gain K = P/(P + sigma^2). Initial offset 0 with zero variance (the
    instrument is referenced at t = 0). sigma may be a scalar, a per-axis array, or (3, n_fix).
    A full reset (gain 1) is the limit sigma -> 0. Causal: offset at line k uses fixes with index <= k."""
    N = p.shape[1]; off = np.zeros((3, N))
    sig = np.broadcast_to(np.asarray(sigma, float).reshape(-1, 1) if np.ndim(sigma) <= 1 else sigma,
                          (3, len(fix_idx))) if len(fix_idx) else None
    for a in axes:
        o, P, tl, k_prev = 0.0, 0.0, 0.0, 0
        for i, k in enumerate(fix_idx):
            off[a, k_prev:k] = o
            P += q[a] * (t[k] - tl); tl = t[k]
            K = P / (P + sig[a, i] ** 2)
            o += K * (fix[a, i] - p[a, k] - o); P *= (1 - K)
            k_prev = k
        off[a, k_prev:] = o
    return off


def zline_residual(pz, obs, n=5):
    """Z: thermal forecast plus the mean residual of the last n completed height-channel lines."""
    N = len(obs.t); cz = pz.copy()
    if obs.zline is None:
        return cz
    r = np.concatenate([[0.0], np.cumsum(obs.zline - pz)])
    for k in range(1, N):
        a = max(0, k - n)
        cz[k] = pz[k] + (r[k] - r[a]) / (k - a)
    return cz


def heathist_weighted(hh, obs, q, sigma=None):
    """Heater history with noise-weighted re-anchoring (lateral) and height-residual Z (line updates)."""
    p = hh.raw(obs)
    sig = obs.fix_sigma if sigma is None else sigma
    c = p + rw_offsets(p, obs.fix_idx, obs.fix, obs.t, q, sig)
    c[2] = zline_residual(p[2], obs)
    return c


def heathist_weighted_plan(hh, obs, tw, q, frame=256):
    """Frame-ahead plan with the same weighted offset, frozen at the frame start."""
    N = len(obs.t)
    p = hh.raw(obs)
    off = rw_offsets(p, obs.fix_idx, obs.fix, obs.t, q, obs.fix_sigma)
    base = hh.plan(obs, tw, frame)              # full-reset plan = programmed forecast + reset offset
    reset = hh.forecast(obs) - p                # reset offset series
    out = base.copy()
    for k0 in range(0, N, frame):
        out[:, k0:k0 + frame] += (off[:, [k0]] - reset[:, [k0]])
    return out


def estimate_q(hh, oc, every=8, floor=0.0025):
    """Random-walk rate (nm^2/s) of the lateral residual, from calibration fixes `every` apart, after
    removing the two fixes' noise variance. Floor = the assumed creep scale (0.05 nm/sqrt(s))^2."""
    r = oc.fix - hh.raw(oc)[:, oc.fix_idx]
    q = np.full(3, floor)
    dt = oc.t[oc.fix_idx[every]] - oc.t[oc.fix_idx[0]]
    for a in range(2):
        d = r[a, every:] - r[a, :-every]
        q[a] = max((np.mean(d ** 2) - 2 * oc.fix_sigma[a] ** 2) / dt, floor)
    return q


class SampleTemperature:
    """Sample temperature from the heater history, calibrated once on run A with a temporary thermometer
    on the sample (the virtual 'S' sensor, read at the calibration fix times). Test time: heater only."""

    def __init__(self, ridge=1.0, taus=HH_TAUS_S):
        self.ridge = ridge; self.taus = taus

    def fit(self, H, S, idx):
        F, _ = _hh_features(H - H[0], self.taus)
        X = F[:, idx].T; y = (S - S[0])[idx]
        self.w = np.linalg.solve(X.T @ X + self.ridge * np.eye(X.shape[1]), X.T @ y)
        return self

    def predict(self, H):
        F, _ = _hh_features(H - H[0], self.taus)
        return self.w @ F
