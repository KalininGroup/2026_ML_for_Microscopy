"""Virtual AFM: the 'truth' simulator that the twin is tested against.

It is deliberately richer than the reduced twin (twin.py):
  * 16 thermal nodes including the enclosure air (holder and frame are discretised, near/far frame sides are separate),
  * nonlinear convection (h ~ dT^0.25) and a temperature-dependent sample-cantilever gap coupling,
  * a heater that can only heat (PI controller with power limit), so cooling is passive and slower,
  * stick-slip of the sample disc on its holder (non-reproducible jumps),
  * temperature-dependent scanner gain, room-temperature fluctuations, random-walk creep,
  * sensors with lag, noise, logging resolution; a cantilever-resonance observable.
The twin only ever sees what a user would log: sensor readings, the heater setpoint,
the height channel and occasional position fixes.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .programme import Programme

CFG_DIR = Path(__file__).resolve().parent.parent / "configs"


def load_config(name="instrument_nominal"):
    p = Path(name)
    if not p.suffix:
        p = CFG_DIR / f"{name}.json"
    return json.loads(p.read_text())


def perturb_config(cfg, seed, scale=0.25):
    """A different physical instrument of the same design: every capacity, conductance, lever arm
    and length is drawn log-normally around nominal (sd = scale), lateral offsets are rotated by
    up to +-30 deg. Used so results are not tuned to one parameter set."""
    rng = np.random.default_rng(seed)
    c = copy.deepcopy(cfg)
    ln = lambda: float(np.exp(rng.normal(0.0, scale)))
    for k, v in c["nodes"].items():
        if k.startswith("_"):
            continue
        v["C"] *= ln(); v["conv"] *= ln()
    c["links"] = [[a, b, g * ln()] for a, b, g in c["links"]]
    m = c["mechanics"]
    for key in ["r_S", "r_H", "r_B", "r_G", "r_P", "r_K"]:
        th = np.deg2rad(rng.uniform(-30, 30)); s = ln()
        x, y = m[key]
        m[key] = [s * (x * np.cos(th) - y * np.sin(th)), s * (x * np.sin(th) + y * np.cos(th))]
    for key in ["frame_L", "h_B", "h_G", "h_P", "h_H"]:
        m[key] *= ln()
    m["bend_dir_deg"] += rng.uniform(-60, 60)
    c["gap"]["G0"] *= ln()
    c["_seed"] = int(seed)
    return c


@dataclass
class TruthRun:
    t: np.ndarray            # s, 1 Hz grid
    setpoint: np.ndarray     # C
    T: np.ndarray            # (n_nodes, N) C
    nodes: list
    T_amb: np.ndarray
    power: np.ndarray        # W
    d: np.ndarray            # (3, N) nm relative tip-sample displacement (x, y, z), zero at t=0
    gain: np.ndarray         # scanner gain factor (1 = nominal)
    sensors: dict            # name -> reading (C), 1 Hz
    f0_t: np.ndarray         # s
    f0: np.ndarray           # Hz shift of cantilever resonance
    slip: np.ndarray         # nm, x contribution from stick-slip
    programme: Programme
    cfg: dict

    def node(self, name):
        return self.T[self.nodes.index(name)]


def _network(cfg):
    names = [k for k in cfg["nodes"] if not k.startswith("_")]
    idx = {k: i for i, k in enumerate(names)}
    C = np.array([cfg["nodes"][k]["C"] for k in names])
    conv = np.array([cfg["nodes"][k]["conv"] for k in names])
    L = np.zeros((len(names), len(names)))
    for a, b, g in cfg["links"]:
        i, j = idx[a], idx[b]
        L[i, j] += g; L[j, i] += g; L[i, i] -= g; L[j, j] -= g
    return names, idx, C, conv, L


class ZeroRNG:
    """Drop-in for numpy's Generator that returns no noise (used for the JS golden test)."""
    def normal(self, loc=0.0, scale=1.0, size=None):
        return np.zeros(size) + loc if size is not None else float(loc)

    def standard_normal(self, size=None):
        return np.zeros(size) if size is not None else 0.0

    def uniform(self, low=0.0, high=1.0, size=None):
        return np.zeros(size) + low if size is not None else float(low)


def simulate(prog: Programme, cfg=None, seed=0, dt=1.0, T0=None, noiseless=False):
    """Run the virtual AFM through a programme. Returns TruthRun on a 1 s grid."""
    cfg = load_config() if cfg is None else cfg
    rng = ZeroRNG() if noiseless else np.random.default_rng(seed)
    names, idx, C, conv, L = _network(cfg)
    n = len(names)
    amb = cfg["ambient"]
    N = int(np.ceil(prog.duration_s / dt)) + 1
    t = np.arange(N) * dt
    sp = prog.setpoint(t)
    phase0 = rng.uniform(0, 2 * np.pi)
    Ta = amb["T_C"] + amb["sine_amp_K"] * np.sin(2 * np.pi * t / amb["sine_period_s"] + phase0)
    Ta = Ta + np.cumsum(rng.normal(0, amb["rw_K_per_sqrt_s"] * np.sqrt(dt), N))
    Ta -= Ta[0] - amb["T_C"] - amb["sine_amp_K"] * np.sin(phase0)
    gap = cfg["gap"]; ex = cfg["convection_exponent"]
    iS, iK, iH = idx["S"], idx["K"], idx["H"]
    ht = cfg["heater"]

    def deriv(T, Tamb, P):
        dT = T - Tamb
        g = conv * (0.6 + 0.4 * (np.abs(dT) / 20.0) ** ex)
        q = L @ T - g * dT
        Tm = 0.5 * (T[iS] + T[iK]) + 273.15
        gg = gap["G0"] + gap["rad_coeff"] * (Tm / 295.0) ** 3
        qg = gg * (T[iS] - T[iK])
        q[iS] -= qg; q[iK] += qg
        q[iH] += P
        return q / C

    # start in the steady state of the controller holding T_start in a room at Ta[0]
    I = 0.0
    T = np.full(n, Ta[0])
    T[iH] = prog.T_start_C
    for _ in range(3):  # Newton on the steady state; heater node fixed at T_start
        T = _steady_state(T, Ta[0], prog.T_start_C, deriv, iH, C)
    P_ss = -deriv(T, Ta[0], 0.0)[iH] * C[iH]
    I = P_ss / ht["Ki_W_per_Ks"]
    Tout = np.zeros((n, N)); P_hist = np.zeros(N)
    hs = T[iH]
    a_s = dt / (ht["sensor_tau_s"] + dt)
    for k in range(N):
        hs += a_s * (T[iH] - hs)
        e = sp[k] - hs
        P = ht["Kp_W_per_K"] * e + ht["Ki_W_per_Ks"] * I
        if 0.0 < P < ht["P_max_W"] or (P <= 0 and e > 0) or (P >= ht["P_max_W"] and e < 0):
            I += e * dt
        P = float(np.clip(P, 0.0, ht["P_max_W"]))
        P_hist[k] = P; Tout[:, k] = T
        k1 = deriv(T, Ta[k], P); k2 = deriv(T + 0.5 * dt * k1, Ta[k], P)
        k3 = deriv(T + 0.5 * dt * k2, Ta[k], P); k4 = deriv(T + dt * k3, Ta[k], P)
        T = T + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    d, gain, slip = mechanics(Tout, names, cfg, rng, dt)
    sens = sensor_readings(Tout, names, cfg, rng, dt)
    s = cfg["sensors"]
    every = int(s["f0_period_s"] / dt)
    f0_t = t[::every]
    TK = Tout[idx["K"], ::every]
    f0 = s["f0_Hz_per_K"] * (TK - TK[0]) + rng.normal(0, s["f0_noise_Hz"], len(f0_t))
    return TruthRun(t=t, setpoint=sp, T=Tout, nodes=names, T_amb=Ta, power=P_hist, d=d, gain=gain,
                    sensors=sens, f0_t=f0_t, f0=f0, slip=slip, programme=prog, cfg=cfg)


def _steady_state(T, Tamb, TH, deriv, iH, C, iters=60):
    """Steady state with the heater node clamped at TH (Newton with numeric Jacobian)."""
    free = np.array([i for i in range(len(T)) if i != iH])
    T = T.copy(); T[iH] = TH
    for _ in range(iters):
        f = deriv(T, Tamb, 0.0)[free]
        if np.max(np.abs(f)) < 1e-12:
            break
        J = np.zeros((len(free), len(free)))
        for jj, j in enumerate(free):
            Tp = T.copy(); Tp[j] += 1e-4
            J[:, jj] = (deriv(Tp, Tamb, 0.0)[free] - f) / 1e-4
        T[free] -= np.linalg.solve(J, f)
    return T


def mechanics(T, names, cfg, rng, dt):
    """Relative tip-sample displacement (nm) from node temperatures. Linear thermo-elastic
    lever arms + frame gradient bending + stick-slip of the sample disc + random-walk creep."""
    m = cfg["mechanics"]; mat = cfg["materials"]
    ix = {k: i for i, k in enumerate(names)}
    dT = T - T[:, :1]
    g = lambda k: dT[ix[k]]
    TB = (g("B1") + g("B2") + g("B3")) / 3.0
    TG = (g("G1") + g("G2")) / 2.0
    TFN = (g("FN1") + g("FN2") + g("FN3")) / 3.0
    TFF = (g("FF1") + g("FF2") + g("FF3")) / 3.0
    TF = 0.5 * (TFN + TFF)
    nm = 1e9
    xy = np.zeros((2, T.shape[1]))
    for key, a, TT, sgn in [("r_S", mat["alpha_steel"], g("S"), 1), ("r_H", mat["alpha_alumina"], g("H"), 1),
                            ("r_B", mat["alpha_steel"], TB, 1), ("r_G", mat["alpha_al"], TG, 1),
                            ("r_P", mat["alpha_al"], g("P"), -1), ("r_K", mat["alpha_si"], g("K"), -1)]:
        xy += sgn * np.outer(np.array(m[key]) * a * nm, TT)
    bend = mat["alpha_al"] * m["frame_L"] ** 2 / (2 * m["frame_w"]) * nm  # nm per K of near-far gradient
    th = np.deg2rad(m["bend_dir_deg"])
    xy -= np.outer([np.cos(th), np.sin(th)], bend * (TFN - TFF))
    z = (g("S") * (mat["alpha_steel"] * m["h_S_steel"] + mat["alpha_si"] * m["h_S_si"]) * nm
         + g("H") * mat["alpha_alumina"] * m["h_H"] * nm
         + TB * mat["alpha_steel"] * m["h_B"] * nm
         + TG * mat["alpha_al"] * m["h_G"] * nm
         - TF * mat["alpha_al"] * m["frame_L"] * nm
         + g("P") * mat["alpha_al"] * m["h_P"] * nm
         + g("K") * m["bimorph_nm_per_K"])
    # stick-slip of the magnetic sample disc on the holder ring (x direction of r_B)
    sl = m["slip"]
    mis = sl["mismatch_nm_per_K"] * (g("S") - g("B1"))
    slip = np.zeros_like(mis); s = 0.0
    thr = sl["threshold_nm"] + sl["threshold_sd_nm"] * rng.standard_normal()
    for k in range(len(mis)):
        exc = mis[k] - s
        if abs(exc) > thr:
            s += sl["release_frac"] * exc
            thr = max(3.0, sl["threshold_nm"] + sl["threshold_sd_nm"] * rng.standard_normal())
        slip[k] = s
    rB = np.array(m["r_B"]); u = rB / (np.linalg.norm(rB) + 1e-30)
    xy += np.outer(u, slip)
    rw = np.cumsum(rng.normal(0, m["rw_nm_per_sqrt_s"] * np.sqrt(dt), (3, T.shape[1])), axis=1)
    d = np.vstack([xy, z[None]]) + rw
    d -= d[:, :1]
    gain = 1.0 + m["scanner_gain_per_K"] * g("P")
    return d, gain, slip


def sensor_readings(T, names, cfg, rng, dt):
    s = cfg["sensors"]; ix = {k: i for i, k in enumerate(names)}
    out = {}
    for name in s["candidates"]:
        tau = cfg["heater"]["sensor_tau_s"] if name == "H" else s["tau_s"]
        res = s["H_resolution_K"] if name == "H" else s["resolution_K"]
        x = T[ix[name]]
        a = dt / (tau + dt)
        y = np.empty_like(x); acc = x[0]
        for k in range(len(x)):
            acc += a * (x[k] - acc); y[k] = acc
        y = y + rng.normal(0, s["noise_K"], len(y))
        out[name] = np.round(y / res) * res
    return out
