"""The digital twin: a 7-node thermal RC network + linear thermo-mechanical read-out, identified from
one calibration run, then run as a Kalman filter that fuses sensors, the height channel and sparse
position fixes, and forecasts drift for the next scan line (prospective correction).

States (temperature rise above the initial steady state, K):
  S  sample, B holder, G stage, FN / FF near / far frame side, P head + scanner, K cantilever.
Input: heater controller temperature H (measured). Ambient is the reference (dT_amb = 0).
Drift read-out (nm): lateral uses [S, B, G, FN-FF, P, K, H]; vertical uses [S, B, G, (FN+FF)/2, P, K, H].
The lateral read-out also carries a slowly varying residual (integrated random walk) that the
Kalman filter estimates: the physics-informed 'GP-like' residual of Cross et al. (2024).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares

NODES = ["S", "B", "G", "FN", "FF", "P", "K"]
# links of the reduced network: (a, b); 'H' is the driven boundary node
LINKS = [("H", "S"), ("H", "B"), ("B", "G"), ("G", "FN"), ("G", "FF"), ("FN", "P"), ("FF", "P"),
         ("P", "K"), ("S", "K")]
# capacities (J/K) a user would estimate from part masses (geometry prior, fixed)
C_PRIOR = {"S": 1.0, "B": 24.0, "G": 240.0, "FN": 450.0, "FF": 450.0, "P": 400.0, "K": 1.5}
# conductance priors (W/K), engineering estimates; identification rescales them
G_PRIOR = {("H", "S"): 0.08, ("H", "B"): 0.08, ("B", "G"): 0.12, ("G", "FN"): 0.2, ("G", "FF"): 0.2,
           ("FN", "P"): 0.2, ("FF", "P"): 0.2, ("P", "K"): 0.01, ("S", "K"): 0.003}
CONV_PRIOR = {"S": 0.004, "B": 0.02, "G": 0.1, "FN": 0.12, "FF": 0.12, "P": 0.08, "K": 0.003}
SENSOR_NODE = {"S": "S", "B1": "B", "B2": "B", "B3": "B", "G1": "G", "G2": "G"}
F0_HZ_PER_K = -5.2   # cantilever spec value used by the twin (Broekmaat 2008 / Ivanov)


def lateral_features(T, H):
    """T (7, N) node rises, H (N,) heater rise -> (7, N) lateral regressors."""
    S, B, G, FN, FF, P, K = T
    return np.vstack([S, B, G, FN - FF, P, K, H])


def vertical_features(T, H):
    S, B, G, FN, FF, P, K = T
    return np.vstack([S, B, G, 0.5 * (FN + FF), P, K, H])


LAT_ROWS = np.array([[1, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0],
                     [0, 0, 0, 1, -1, 0, 0], [0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 1]], float)
VER_ROWS = np.array([[1, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0],
                     [0, 0, 0, .5, .5, 0, 0], [0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 1]], float)


@dataclass
class Twin:
    logmult: np.ndarray = field(default_factory=lambda: np.zeros(len(LINKS) + len(NODES)))
    D: np.ndarray = field(default_factory=lambda: np.zeros((3, 7)))   # nm/K, rows x, y, z
    sensor_gain: dict = field(default_factory=dict)                     # sensor -> K/K of its node
    f0_gain: float = F0_HZ_PER_K
    dt: float = 1.0
    cool_law: tuple = (0.0, -1.0 / 300.0)   # passive heater cooling dH/dt = a + b*H (C/s), fitted

    # ---------------- thermal network ----------------
    def matrices(self):
        n = len(NODES); ix = {k: i for i, k in enumerate(NODES)}
        m = np.exp(self.logmult)
        A = np.zeros((n, n)); b = np.zeros(n)
        for j, (a, c) in enumerate(LINKS):
            g = G_PRIOR[(a, c)] * m[j]
            if a == "H":
                A[ix[c], ix[c]] -= g; b[ix[c]] += g
            else:
                i, k = ix[a], ix[c]
                A[i, k] += g; A[k, i] += g; A[i, i] -= g; A[k, k] -= g
        for j, k in enumerate(NODES):
            A[ix[k], ix[k]] -= CONV_PRIOR[k] * m[len(LINKS) + j]
        Cv = np.array([C_PRIOR[k] for k in NODES])
        return A / Cv[:, None], b / Cv

    def discrete(self):
        A, b = self.matrices(); n = len(NODES)
        M = np.zeros((n + 1, n + 1)); M[:n, :n] = A; M[:n, n] = b
        E = expm(M * self.dt)
        return E[:n, :n], E[:n, n]

    def time_constants_min(self):
        A, _ = self.matrices()
        return np.sort(-1.0 / np.linalg.eigvals(A).real) / 60.0

    def simulate(self, dH):
        """Open-loop node rises (7, N) for a heater-rise series dH (N,) (zero-order hold)."""
        Ad, bd = self.discrete()
        T = np.zeros((len(NODES), len(dH))); x = np.zeros(len(NODES))
        for k in range(len(dH)):
            T[:, k] = x
            x = Ad @ x + bd * dH[k]
        return T

    def drift(self, T, dH):
        lat = lateral_features(T, dH); ver = vertical_features(T, dH)
        return np.vstack([self.D[0] @ lat, self.D[1] @ lat, self.D[2] @ ver])

    def output_rows(self):
        """Linear maps state->drift (3, 7) and heater->drift (3,) for the Kalman filter."""
        C = np.zeros((3, 7)); h = np.zeros(3)
        for r in range(2):
            C[r] = self.D[r, :6] @ LAT_ROWS; h[r] = self.D[r, 6]
        C[2] = self.D[2, :6] @ VER_ROWS; h[2] = self.D[2, 6]
        return C, h


# ---------------- identification from one calibration run ----------------

# prior scale of the lever arms (nm/K): a 1-10 mm offset or stack height times a CTE of 1-2e-5 /K
D_PRIOR_SD = (300.0, 300.0, 1500.0)


def _fit_readout(T, dH, obs):
    """Given simulated node rises, fit drift gains D (nm/K) by weighted least squares on position fixes
    (x, y, z) and line-mean z, with a Gaussian prior D ~ N(0, D_PRIOR_SD^2) (physical lever-arm scale).
    Returns D and the weighted residual vector."""
    fi = obs.fix_idx
    lat = lateral_features(T, dH); ver = vertical_features(T, dH)
    D = np.zeros((3, 7)); res = []
    for r in range(3):
        F = (lat if r < 2 else ver)
        X = F[:, fi].T / obs.fix_sigma[r]; y = obs.fix[r] / obs.fix_sigma[r]
        if r == 2 and obs.zline is not None:
            X = np.vstack([X, F[:, ::5].T / obs.zline_sigma]); y = np.concatenate([y, obs.zline[::5] / obs.zline_sigma])
        lam = 1.0 / D_PRIOR_SD[r] ** 2
        coef = np.linalg.solve(X.T @ X + lam * np.eye(7), X.T @ y)
        D[r] = coef; res.append(np.concatenate([X @ coef - y, coef / D_PRIOR_SD[r]]))
    return D, np.concatenate(res)


def _fit_sensors(T, obs):
    ix = {k: i for i, k in enumerate(NODES)}
    gains = {}; res = []
    for name, y in obs.sensors.items():
        x = T[ix[SENSOR_NODE[name]]]; yy = y - y[0]
        a = float(x @ yy / (x @ x + 1e-9)); gains[name] = a
        res.append((a * x - yy)[::5] / 0.05)
    if obs.f0 is not None:
        k = np.searchsorted(obs.t, obs.f0_t).clip(0, len(obs.t) - 1)
        x = T[ix["K"], k]; yy = obs.f0 - obs.f0[0]
        a = float(x @ yy / (x @ x + 1e-9)); gains["f0"] = a
        res.append((a * x - yy) / 0.5)
    return gains, (np.concatenate(res) if res else np.zeros(0))


def identify(obs, prior_sd=1.0, verbose=False):
    """Fit the 16 log-multipliers of the thermal network (variable projection: drift and sensor gains
    are solved linearly inside), regularised toward the engineering prior."""
    dH = obs.H - obs.H[0]

    def resid(theta):
        tw = Twin(logmult=theta)
        T = tw.simulate(dH)
        _, r1 = _fit_readout(T, dH, obs)
        _, r2 = _fit_sensors(T, obs)
        return np.concatenate([r1, r2, theta / prior_sd])

    sol = least_squares(resid, np.zeros(len(LINKS) + len(NODES)), method="trf", x_scale=1.0,
                        diff_step=1e-3, max_nfev=60, verbose=2 if verbose else 0)
    tw = Twin(logmult=sol.x)
    T = tw.simulate(dH)
    tw.D, _ = _fit_readout(T, dH, obs)
    g, _ = _fit_sensors(T, obs)
    tw.f0_gain = g.pop("f0", F0_HZ_PER_K)
    tw.sensor_gain = g
    tw.cost = float(sol.cost)
    tw.cool_law = fit_cool_law(obs)
    return tw


def fit_cool_law(obs):
    """Passive cooling of the heater when the setpoint falls faster than it can follow."""
    H = obs.H.astype(float)
    k = np.arange(5, len(H) - 5)
    dHdt = (H[k + 5] - H[k - 5]) / (10 * (obs.t[1] - obs.t[0]))
    m = (obs.setpoint[k] < H[k] - 1.0) & (dHdt < 0)
    if m.sum() < 20:
        return (0.0, -1.0 / 300.0)
    X = np.vstack([np.ones(m.sum()), H[k][m]]).T
    a, b = np.linalg.lstsq(X, dHdt[m], rcond=None)[0]
    return (float(a), float(min(b, -1e-4)))
