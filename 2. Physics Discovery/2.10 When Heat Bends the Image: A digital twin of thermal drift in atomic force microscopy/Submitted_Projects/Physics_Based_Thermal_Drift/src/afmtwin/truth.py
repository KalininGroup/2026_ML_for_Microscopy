"""Synthetic 'ground-truth' instrument: thermal RC network -> sensors -> X/Y/Z tip-sample drift.

Thermal components (lumped nodes, temperatures are rises above ambient, K):
  0 stage    heater plate under the sample (heated, PI-controlled)
  1 holder   sample holder / puck carrying the sample
  2 scanner  XYZ piezo scanner below the stage
  3 frame    microscope base + column (large thermal mass, slow)
  4 head     cantilever holder / optical-lever head (coupled via frame and air gap)

    C_i dT_i/dt = sum_j G_ij (T_j - T_i) - g_i (1 + beta T_i) T_i + P(t) delta_i0

P(t) comes from a saturated PI controller tracking the setpoint on the stage thermocouple.
The temperature-dependent loss (beta) mimics convection/radiation and makes heating and
cooling asymmetric; heating is powered while cooling is passive.

Mechanics (relative sample-minus-tip displacement, nm):
    d_k(t) = sum_j alpha_kj T_j(t) + gamma_k (T_holder - T_scanner)     (expansion + gradient bending)
             + backlash(alpha_clamp T_holder; width w)   [X only, clamp play -> hysteresis]
             + v_k t (creep / room drift) + OU_k(t) (unmodelled stochastic drift)

Only the stage setpoint, four holder sensors, a cantilever-resonance observable and AFM
images are visible to the identified twin. Head and frame temperatures are hidden.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

NODES = ["stage", "holder", "scanner", "frame", "head"]
AXES = ["x", "y", "z"]


@dataclass
class ThermalParams:
    C: np.ndarray = field(default_factory=lambda: np.array([4.0, 12.0, 80.0, 1500.0, 60.0]))  # J/K
    # symmetric conductances between nodes (W/K)
    G_pairs: dict = field(default_factory=lambda: {
        (0, 1): 0.40,   # stage-holder (clamped contact)
        (0, 2): 0.10,   # stage-scanner (insulating mount)
        (2, 3): 0.25,   # scanner-frame
        (1, 4): 0.03,   # holder-head (air gap convection + radiation)
        (3, 4): 0.15,   # frame-head
    })
    g_loss: np.ndarray = field(default_factory=lambda: np.array([0.03, 0.02, 0.01, 0.35, 0.05]))  # W/K
    beta: float = 0.01        # 1/K, temperature dependence of losses
    Kp: float = 1.0           # W/K
    Ki: float = 0.02          # W/(K s)
    P_max: float = 10.0       # W


@dataclass
class MechParams:
    # alpha[k, j]: nm per K of node j on axis k (sample relative to tip)
    alpha: np.ndarray = field(default_factory=lambda: np.array([
        #  stage holder scanner frame  head
        [0.0,  6.0,  0.0, -12.0, -8.0],   # x
        [0.0,  2.0,  0.0,   8.0,  5.0],   # y
        [0.0, 30.0, 20.0, -35.0, -10.0],  # z  (+ = sample towards tip -> apparent height up)
    ]))
    gamma: np.ndarray = field(default_factory=lambda: np.array([4.0, -3.0, 0.0]))  # nm/K gradient bending
    clamp_alpha: float = 3.0     # nm/K, holder-driven X slip through the clamp
    clamp_width: float = 12.0    # nm, backlash (play) width
    creep_v: np.ndarray = field(default_factory=lambda: np.array([0.4, -0.3, 0.5]) / 60.0)  # nm/s
    ou_sigma: np.ndarray = field(default_factory=lambda: np.array([1.5, 1.5, 2.0]))  # nm (stationary)
    ou_tau: float = 600.0        # s


@dataclass
class SensorSpec:
    name: str
    weights: np.ndarray  # over NODES
    tau: float           # s, sensor response time
    sigma: float         # K, white noise
    bias_sd: float = 0.1  # K, per-run calibration offset
    quant: float = 0.01   # K


DEFAULT_SENSORS = [
    SensorSpec("S1_heater_tc", np.array([1.0, 0, 0, 0, 0]), 1.0, 0.02, 0.05),
    SensorSpec("S2_holder_centre", np.array([0.15, 0.85, 0, 0, 0]), 3.0, 0.03),
    SensorSpec("S3_holder_edge", np.array([0.0, 0.6, 0.3, 0.1, 0]), 5.0, 0.03),
    SensorSpec("S4_holder_base", np.array([0.0, 0.3, 0.5, 0.2, 0]), 8.0, 0.05),
]
# Optional cantilever observable: free-resonance shift, f0 drifts with head temperature
CANTILEVER_HZ_PER_K = -25.0
CANTILEVER_NOISE_HZ = 2.0


def _G_matrix(tp: ThermalParams) -> np.ndarray:
    n = len(tp.C)
    G = np.zeros((n, n))
    for (i, j), g in tp.G_pairs.items():
        G[i, j] += g
        G[j, i] += g
    return G


def simulate_thermal(programme, tp: ThermalParams | None = None, dt: float = 1.0):
    """Integrate the RC network with RK4. Returns t, T (n_t x 5), heater power P."""
    tp = tp or ThermalParams()
    G = _G_matrix(tp)
    Gsum = G.sum(1)
    t = np.arange(0.0, programme.duration + dt, dt)
    sp = programme.setpoint(t)
    T = np.zeros((len(t), len(tp.C)))
    P = np.zeros(len(t))
    x = np.zeros(len(tp.C))
    integ = 0.0

    def rhs(x, p):
        loss = tp.g_loss * (1 + tp.beta * x) * x
        dx = (G @ x - Gsum * x - loss) / tp.C
        dx[0] += p / tp.C[0]
        return dx

    for n in range(len(t)):
        T[n] = x
        e = sp[n] - x[0]
        p_unsat = tp.Kp * e + tp.Ki * integ
        p = min(max(p_unsat, 0.0), tp.P_max)
        if p == p_unsat:  # conditional integration (anti-windup)
            integ += e * dt
        P[n] = p
        k1 = rhs(x, p)
        k2 = rhs(x + 0.5 * dt * k1, p)
        k3 = rhs(x + 0.5 * dt * k2, p)
        k4 = rhs(x + dt * k3, p)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, T, P


def _first_order(u, tau, dt):
    a = np.exp(-dt / tau)
    y = np.empty_like(u)
    acc = u[0]
    for i, ui in enumerate(u):
        acc = a * acc + (1 - a) * ui
        y[i] = acc
    return y


def simulate_sensors(t, T, rng, sensors=DEFAULT_SENSORS, dt_sample: float = 1.0):
    """Virtual holder sensors: weighted node mix -> sensor lag -> bias + noise -> quantisation."""
    dt = t[1] - t[0]
    step = max(1, int(round(dt_sample / dt)))
    out = {"t": t[::step]}
    for s in sensors:
        clean = _first_order(T @ s.weights, s.tau, dt)
        meas = clean + rng.normal(0, s.bias_sd) + rng.normal(0, s.sigma, len(t))
        meas = np.round(meas / s.quant) * s.quant
        out[s.name] = meas[::step]
        out[s.name + "_clean"] = clean[::step]
    f = CANTILEVER_HZ_PER_K * T[:, 4] + rng.normal(0, CANTILEVER_NOISE_HZ, len(t))
    out["cantilever_df_Hz"] = f[::step]
    return out


def _backlash(u, width):
    """Play operator: output follows input only when it leaves a band of +-width/2."""
    y = np.empty_like(u)
    yi = 0.0
    h = width / 2
    for i, ui in enumerate(u):
        if ui - yi > h:
            yi = ui - h
        elif yi - ui > h:
            yi = ui + h
        y[i] = yi
    return y


def simulate_drift(t, T, rng, mp: MechParams | None = None, components: bool = False):
    """Relative tip-sample displacement (n_t x 3, nm)."""
    mp = mp or MechParams()
    dt = t[1] - t[0]
    expansion = T @ mp.alpha.T
    bending = np.outer(T[:, 1] - T[:, 2], mp.gamma)
    clamp = np.zeros_like(expansion)
    clamp[:, 0] = _backlash(mp.clamp_alpha * T[:, 1], mp.clamp_width)
    creep = np.outer(t, mp.creep_v)
    a = np.exp(-dt / mp.ou_tau)
    ou = np.zeros_like(expansion)
    s = mp.ou_sigma * np.sqrt(1 - a**2)
    for n in range(1, len(t)):
        ou[n] = a * ou[n - 1] + s * rng.standard_normal(3)
    d = expansion + bending + clamp + creep + ou
    if components:
        return d, dict(expansion=expansion, bending=bending, clamp=clamp, creep=creep, ou=ou)
    return d


@dataclass
class TruthRun:
    programme: object
    t: np.ndarray
    T: np.ndarray
    P: np.ndarray
    sensors: dict
    drift: np.ndarray
    parts: dict

    def drift_at(self, tq):
        """Linear interpolation of the true drift at arbitrary times (n x 3)."""
        return np.stack([np.interp(tq, self.t, self.drift[:, k]) for k in range(3)], -1)


def run_truth(programme, seed: int = 0, tp=None, mp=None, sensors=DEFAULT_SENSORS) -> TruthRun:
    rng = np.random.default_rng(seed)
    t, T, P = simulate_thermal(programme, tp)
    sens = simulate_sensors(t, T, rng, sensors)
    d, parts = simulate_drift(t, T, rng, mp, components=True)
    return TruthRun(programme, t, T, P, sens, d, parts)
