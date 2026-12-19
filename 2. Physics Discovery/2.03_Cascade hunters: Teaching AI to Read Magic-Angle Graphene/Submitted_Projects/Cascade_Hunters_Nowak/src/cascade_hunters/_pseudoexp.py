# Copied from https://github.com/omniscale-ai/tbg-ipt (src/pseudoexp.py, commit ce4ddf0), MIT License.
"""Pseudo-experiment: a theory cascade A(w, nu) passed through a model of the STM measurement.

Output has the format of the raw STM data of Wong et al., Nature 582, 198 (2020), Zenodo 3653524:
bias [mV] x gate [V], didv [nS], current [nA], arrays (n_bias, n_gate),
plus a hidden truth dict (source, all sampled parameters, seed, nu_true per gate column).

Only instrument (nuisance) parameters are sampled here. Physical parameters (U, T_theory, theta, phase, solver)
belong to the theory source and are not touched. No physics is added (no strain, no extra peaks).

    python src/pseudoexp.py --theory runs/d01_pos runs/d01_neg --n 4 --seed 0 --out pseudo/
"""
import sys, json, argparse, hashlib
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from scipy.signal import fftconvolve

KB = 0.08617333  # meV / K


# ----------------------------------------------------------------------------- theory source
@dataclass
class TheoryCascade:
    w: np.ndarray            # (n_w,) meV, relative to E_F
    nu: np.ndarray           # (n_nu,) sorted
    Af: np.ndarray           # (n_nu, n_w) f-projected spectral function (sum over 4 f orbitals)
    Ac: np.ndarray           # (n_nu, n_w) c-projected (sum over 8 c orbitals)
    meta: dict = field(default_factory=dict)

    @classmethod
    def load(cls, *dirs, converged_only=True):
        """Union of nu_*.npz files from tbg-ipt sweeps; a later directory overrides the same nu."""
        R, src = {}, []
        for d in dirs:
            for f in sorted(Path(d).glob("nu_*.npz")):
                r = np.load(f)
                if converged_only and not bool(r["converged"]):
                    print(f"[pseudoexp] skip non-converged {f}", file=sys.stderr)
                    continue
                R[round(float(f.stem[3:]), 3)] = r
            src.append(str(d))
        if not R:
            raise ValueError(f"no converged points in {dirs}")
        nus = np.array(sorted(R))
        r0 = R[nus[0]]
        w = r0["w"]
        for n in nus:
            assert np.allclose(R[n]["w"], w), "frequency grids differ between theory points"
        Af = np.array([-R[n]["Gloc"][:, 8:].imag.sum(1) / np.pi for n in nus])
        Ac = np.array([-R[n]["Gloc"][:, :8].imag.sum(1) / np.pi for n in nus])
        meta = dict(source=src, solver="THF+DMFT(IPT, real axis)", T=float(r0["T"]),
                    sample_len=int(r0["sample_len"]), n_points=len(nus),
                    max_dnu=float(np.max(np.diff(nus))) if len(nus) > 1 else None)
        return cls(w, nus, Af, Ac, meta)


# ----------------------------------------------------------------------------- priors
# Defaults calibrated on Wong et al. 2020 (Zenodo 3653524), Fig. 1 low-res raw data, where marked [W].
DEFAULT_PRIOR = {
    "r_cf":          ("loguniform", 0.1, 1.0),      # c weight relative to f at the tip (AA site)
    "sigma_nu":      ("uniform", 0.0, 0.05),        # nu inhomogeneity under the tip
    "T_exp":         ("uniform", 0.4, 5.0),         # K, measurement temperature (check per dataset)
    "V_mod":         ("uniform", 0.5, 2.0),         # mV peak, lock-in modulation
    "sigma_E":       ("uniform", 0.0, 2.0),         # meV, extra Gaussian broadening
    "dE0":           ("normal", 0.0, 0.5),          # meV, bias offset
    "gamma_tip":     ("fixed", 0.0),                # meV per nu, tip-induced gating (off by default)
    "kappa":         ("uniform", -0.3, 0.3),        # transmission slope: exp(kappa * E / 100 meV)
    "c1":            ("uniform", -2e-3, 2e-3),      # 1/meV, tip DOS linear term
    "c2":            ("uniform", -1e-5, 1e-5),      # 1/meV^2, tip DOS quadratic term
    "V_set":         ("fixed", -75.0),              # mV [W]: current is most gate-constant at -75 mV
    "I_set":         ("fixed", -0.55),              # nA [W]
    "V_cnp":         ("normal", 0.5, 0.5),          # V [W]: nu = -4 / +4 at -37.5 / +38.5 V
    "dV_per_nu":     ("normal", 9.5, 0.3),          # V per unit nu [W]
    "c_nl":          ("fixed", 0.0),                # V, quadratic term of the gate map
    "col_jitter":    ("uniform", 0.02, 0.08),       # log-sigma of per-column scale [W: 2.5-7 %]
    "noise_white":   ("uniform", 0.02, 0.05),       # relative to local dI/dV [W: 3-4 %]
    "noise_floor":   ("uniform", 0.005, 0.02),      # relative to median dI/dV [W: min dI/dV ~ -0.3 nS]
    "noise_pink":    ("uniform", 0.0, 0.02),        # 1/f along bias, relative to median dI/dV
    "p_glitch":      ("uniform", 0.0, 0.02),        # fraction of columns with a tip jump
    "current_noise": ("fixed", 0.005),              # nA
}


def sample_params(prior, rng):
    out = {}
    for k, spec in prior.items():
        kind = spec[0]
        if kind == "fixed":
            out[k] = float(spec[1])
        elif kind == "uniform":
            out[k] = float(rng.uniform(spec[1], spec[2]))
        elif kind == "loguniform":
            out[k] = float(np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2]))))
        elif kind == "normal":
            out[k] = float(rng.normal(spec[1], spec[2]))
        else:
            raise ValueError(f"unknown prior kind {kind} for {k}")
    return out


def nuisance_off():
    """Parameters that switch every distortion off (identity test)."""
    p = {k: 0.0 for k in DEFAULT_PRIOR}
    p.update(r_cf=0.0, T_exp=0.0, V_mod=0.0, V_set=-75.0, I_set=-0.55, V_cnp=0.0, dV_per_nu=9.5)
    return p


# ----------------------------------------------------------------------------- grid
@dataclass
class Grid:
    bias: np.ndarray   # mV
    gate: np.ndarray   # V

    @classmethod
    def like(cls, name="wong2020-low"):
        if name == "wong2020-low":      # [W] 188 bias points -75..74.6 mV, 101 gate points -50..50 V
            return cls(np.linspace(-75.0, 74.6, 188), np.linspace(-50.0, 50.0, 101))
        if name == "wong2020-high":     # [W] 151 bias points -75..75 mV, 285 gate points -40..2.6 V
            return cls(np.linspace(-75.0, 75.0, 151), np.linspace(-40.0, 2.6, 285))
        raise ValueError(name)


# ----------------------------------------------------------------------------- kernels
def _kernel(x, kind, s):
    """Normalised (sum = 1) kernel sampled on offsets x; s <= 0 or narrower than the grid -> delta."""
    dx = x[1] - x[0]
    k = np.zeros_like(x)
    if kind == "thermal" and s > 0:                     # -df/dE at kT = s
        k = 1.0 / (4 * s * np.cosh(x / (2 * s)) ** 2)
    elif kind == "lockin" and s > 0:                     # 2/(pi V^2) sqrt(V^2 - x^2), V = peak amplitude
        k = np.sqrt(np.clip(s ** 2 - x ** 2, 0, None))
    elif kind == "gauss" and s > 0:
        k = np.exp(-0.5 * (x / s) ** 2)
    if k.sum() * dx < 1e-12 or (s > 0 and np.count_nonzero(k > 1e-3 * k.max()) < 2):
        k = (np.abs(x) < dx / 2).astype(float)
    return k / k.sum()


def broaden(L, w, T_exp, V_mod, sigma_E):
    """Convolve each row of L(nu, w) with thermal, lock-in and Gaussian kernels on the uniform w grid."""
    dw = w[1] - w[0]
    half = int(np.ceil(max(10 * KB * T_exp, V_mod, 5 * sigma_E, 2 * dw) / dw))
    x = np.arange(-half, half + 1) * dw
    k = _kernel(x, "thermal", KB * T_exp)
    k = np.convolve(k, _kernel(x, "lockin", V_mod), mode="same")
    k = np.convolve(k, _kernel(x, "gauss", sigma_E), mode="same")
    k /= k.sum()
    return fftconvolve(L, k[None, :], mode="same", axes=1)


def _pink(n, rng):
    f = np.fft.rfftfreq(n)
    spec = np.zeros_like(f)
    spec[1:] = 1 / np.sqrt(f[1:])
    x = np.fft.irfft(spec * np.exp(2j * np.pi * rng.uniform(size=f.size)), n)
    return x / (x.std() + 1e-12)


# ----------------------------------------------------------------------------- forward model
def gate_to_nu(gate, V_cnp, dV_per_nu, c_nl=0.0):
    """Inverse of V_g = V_cnp + nu*dV + c_nl*nu^2."""
    if abs(c_nl) < 1e-12:
        return (gate - V_cnp) / dV_per_nu
    a, b, c = c_nl, dV_per_nu, V_cnp - gate
    return (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)


def make_pseudo(cascade, params, grid=None, rng=None, max_nu_gap=0.051, clip_gate=True, noise=True):
    rng = np.random.default_rng() if rng is None else rng
    grid = Grid.like() if grid is None else grid
    p = params
    w, tnu = cascade.w, cascade.nu

    # Stage 5 first (it decides which columns exist): gate -> true nu
    nu_true = gate_to_nu(grid.gate, p["V_cnp"], p["dV_per_nu"], p["c_nl"])
    keep = (nu_true >= tnu[0] - 1e-9) & (nu_true <= tnu[-1] + 1e-9) if clip_gate else np.ones_like(nu_true, bool)
    gate, nu_true = grid.gate[keep], nu_true[keep]

    # Stage 1+2: LDOS at the tip; nearest theory point (never blend across a jump), Gauss-Hermite smear in nu
    xs, ws = np.polynomial.hermite_e.hermegauss(7)
    ws = ws / ws.sum()
    L_all = cascade.Af + p["r_cf"] * cascade.Ac
    L = np.zeros((len(nu_true), len(w)))
    for j, n in enumerate(nu_true):
        pts = n + p["sigma_nu"] * xs if p["sigma_nu"] > 0 else np.array([n])
        wts = ws if p["sigma_nu"] > 0 else np.array([1.0])
        for q, wt in zip(np.clip(pts, tnu[0], tnu[-1]), wts):
            i = int(np.argmin(np.abs(tnu - q)))
            if abs(tnu[i] - q) > max_nu_gap:
                raise ValueError(f"theory grid too coarse: nearest point to nu={q:.3f} is {tnu[i]:.3f} "
                                 f"(gap {abs(tnu[i]-q):.3f} > max_nu_gap {max_nu_gap})")
            L[j] += wt * L_all[i]

    # Stage 3: energy resolution, then shifts (bias offset, tip gating) by evaluating at E - dE0 - gamma*nu
    Lb = broaden(L, w, p["T_exp"], p["V_mod"], p["sigma_E"])
    V = grid.bias
    Ltip = np.array([np.interp(V - p["dE0"] - p["gamma_tip"] * n, w, row) for n, row in zip(nu_true, Lb)]).T

    # Stage 4: transmission and tip DOS, current, setpoint normalisation (per column)
    tau = np.exp(p["kappa"] * V / 100.0) * (1 + p["c1"] * V + p["c2"] * V ** 2)
    g_raw = np.clip(tau, 1e-3, None)[:, None] * Ltip                     # arbitrary units per mV
    I_raw = np.concatenate([np.zeros((1, g_raw.shape[1])),
                            np.cumsum(0.5 * (g_raw[1:] + g_raw[:-1]) * np.diff(V)[:, None], 0)])
    I_raw -= np.array([np.interp(0.0, V, c) for c in I_raw.T])[None, :]  # I(V=0) = 0
    I_at_set = np.array([np.interp(p["V_set"], V, c) for c in I_raw.T])
    s = p["I_set"] / np.where(np.abs(I_at_set) > 1e-12, I_at_set, np.nan)
    current = I_raw * s[None, :]                                          # nA
    didv = 1e3 * g_raw * s[None, :]                                       # nA/mV -> nS

    # Stage 6: noise and artefacts
    if noise:
        jit = np.exp(rng.normal(0, p["col_jitter"], size=didv.shape[1]))
        didv *= jit[None, :]; current *= jit[None, :]
        med = np.nanmedian(didv)
        didv = (didv + p["noise_white"] * np.abs(didv) * rng.normal(size=didv.shape)
                + p["noise_floor"] * med * rng.normal(size=didv.shape))
        if p["noise_pink"] > 0:
            didv += p["noise_pink"] * med * np.stack([_pink(len(V), rng) for _ in range(didv.shape[1])], 1)
        glitch = rng.uniform(size=didv.shape[1]) < p["p_glitch"]
        g = np.exp(rng.normal(0, 0.7, size=glitch.sum()))
        didv[:, glitch] *= g[None, :]; current[:, glitch] *= g[None, :]
        current += p["current_noise"] * rng.normal(size=current.shape)
    else:
        glitch = np.zeros(didv.shape[1], bool)

    truth = dict(source=cascade.meta, params=p, nu_true=nu_true.tolist(), glitch_columns=np.where(glitch)[0].tolist(),
                 grid=dict(n_bias=len(V), n_gate=len(gate), bias=[float(V[0]), float(V[-1])],
                           gate=[float(gate[0]), float(gate[-1])]), max_nu_gap=max_nu_gap)
    return dict(bias=V, gate=gate, didv=didv, current=current, res="pseudo", truth=truth)


def save(pe, out_dir):
    d = Path(out_dir); d.mkdir(parents=True, exist_ok=True)
    for k in ("bias", "gate", "didv", "current"):
        np.save(d / f"{k}.npy", pe[k])
    (d / "truth.json").write_text(json.dumps(pe["truth"], indent=1))


def load(out_dir):
    d = Path(out_dir)
    return dict(**{k: np.load(d / f"{k}.npy") for k in ("bias", "gate", "didv", "current")}, res="pseudo")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--theory", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid", default="wong2020-low")
    ap.add_argument("--max_nu_gap", type=float, default=0.051)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cas = TheoryCascade.load(*a.theory)
    for k in range(a.n):
        rng = np.random.default_rng(a.seed + k)
        p = sample_params(DEFAULT_PRIOR, rng)
        pe = make_pseudo(cas, p, Grid.like(a.grid), rng, max_nu_gap=a.max_nu_gap)
        pe["truth"]["seed"] = a.seed + k
        tag = hashlib.sha1(json.dumps(p, sort_keys=True).encode()).hexdigest()[:8]
        save(pe, Path(a.out) / f"pe_{a.seed + k:03d}_{tag}")
        print(f"pe_{a.seed + k:03d}_{tag}: {pe['didv'].shape} gate {pe['gate'][0]:.1f}..{pe['gate'][-1]:.1f} V")
